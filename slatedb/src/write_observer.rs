//! Synchronous write and lifecycle observer for external caches and wrappers.
//!
//! Attach a [`WriteObserver`] with
//! [`DbBuilder::with_write_observer`](crate::DbBuilder::with_write_observer) or
//! [`DbReaderBuilder::with_write_observer`](crate::DbReaderBuilder::with_write_observer). SlateDB
//! owns the observer and invokes it in ascending sequence order on a single task before readers
//! observe the new sequence number.
//!
//! # Quick start
//!
//! ```
//! use std::sync::{Arc, Mutex};
//!
//! use slatedb::object_store::memory::InMemory;
//! use slatedb::write_observer::WriteObserver;
//! use slatedb::{Db, Error, RowEntry};
//!
//! struct SeqLog(Arc<Mutex<Vec<(u64, usize)>>>);
//!
//! impl WriteObserver for SeqLog {
//!     fn write(&mut self, seq: u64, entries: &[RowEntry]) {
//!         self.0.lock().unwrap().push((seq, entries.len()));
//!     }
//! }
//!
//! #[tokio::main]
//! async fn main() -> Result<(), Error> {
//!     let log = Arc::new(Mutex::new(Vec::new()));
//!     let db = Db::builder("/tmp/write_observer_example", Arc::new(InMemory::new()))
//!         .with_write_observer(Box::new(SeqLog(log.clone())))
//!         .build()
//!         .await?;
//!     db.put(b"k1", b"v1").await?;
//!     assert_eq!(*log.lock().unwrap(), vec![(1, 1)]);
//!     db.close().await
//! }
//! ```
//!
//! # Lifecycle and threading
//!
//! - Startup callbacks ([`WriteObserver::open`] and startup WAL replay through
//!   [`WriteObserver::write`]) run sequentially on the `build()` caller task before `build()`
//!   returns.
//! - Live callbacks ([`WriteObserver::write`] and [`WriteObserver::mark_changed`]) run
//!   sequentially on one task: the batch writer on [`Db`](crate::Db), or the manifest poller on
//!   [`DbReader`](crate::DbReader).
//! - SlateDB drops the observer when the database or reader stops (close, fence, or background
//!   task error), even while [`Db`](crate::Db), [`DbReader`](crate::DbReader), or snapshot handles
//!   remain alive. Implement [`Drop`] on the observer if you need a close hook.
//! - Sequence numbers advance monotonically across `open`, `write`, and `mark_changed`. Store any
//!   observer-local state (such as the previous watermark) directly on `self`.
//! - On [`Db`](crate::Db), [`WriteObserver::write`] runs after memtable insertion and strictly
//!   before [`Db::last_committed_seq`](crate::Db::last_committed_seq) advances to `seq`.
//! - On [`DbReader`](crate::DbReader), [`WriteObserver::mark_changed`] and
//!   [`WriteObserver::write`] run strictly before the reader's state and
//!   [`DbReader::last_committed_seq`](crate::DbReader::last_committed_seq) advance.
//! - Do not combine a [`WriteObserver`] with compaction filters or segment drains. They drop or
//!   modify rows outside the write path without advancing sequence numbers.
//!   [`DbBuilder::build`](crate::DbBuilder::build) rejects configuring an embedded compaction
//!   filter, or both a segment extractor and an embedded custom compaction scheduler, with a
//!   [`WriteObserver`]. Do not run standalone compactors or workers with compaction filters or
//!   segment drains against an observed database. A caller that submits segment drains itself
//!   (through [`Admin::submit_compaction`](crate::admin::Admin::submit_compaction)) must
//!   invalidate the drained segments in its observer on [`Db`](crate::Db) once they are gone;
//!   [`DbReader`](crate::DbReader) reports them through [`WriteObserver::mark_changed`].

use std::ops::{Bound, RangeBounds};

use crate::bytes_range::{ByteRangeBounds, BytesRange};
use crate::mem_table::KVTable;
use crate::types::RowEntry;

/// Synchronous write and lifecycle observer owned by a [`Db`](crate::Db) or
/// [`DbReader`](crate::DbReader).
///
/// Implement [`Self::write`]; other methods provide no-op defaults. SlateDB drops the observer
/// when the writer or reader stops. See the [module documentation](self) for ordering and
/// threading guarantees.
pub trait WriteObserver: Send + 'static {
    /// Notifies the observer when a [`Db`](crate::Db) or [`DbReader`](crate::DbReader) opens.
    ///
    /// Runs on the `build()` caller task after loading the manifest and before startup WAL
    /// replay feeds entries above `last_l0_seq`. A persistent cache whose saved watermark is
    /// below `last_l0_seq` must clear or invalidate stale state here.
    fn open(&mut self, _last_l0_seq: u64) {}

    /// Observes one committed sequence number in ascending order.
    ///
    /// Entries arrive in ascending key order with sequence number `seq`. `entries` may be empty
    /// when `seq` advances with no row changes.
    fn write(&mut self, _seq: u64, _entries: &[RowEntry]);

    /// Marks key `ranges` as changed up to `seq` on [`DbReader`](crate::DbReader) when a new state
    /// includes L0 writes that the reader did not replay from WAL, or drops the keys of segments
    /// that a drain emptied (RFC 0024).
    ///
    /// Runs strictly before the reader's state and sequence number advance to `seq`. For L0
    /// writes, `ranges` holds the effective key ranges of the unreplayed L0 SSTs, or
    /// `[KeyRange::all()]` when SlateDB cannot isolate them. For drains, it holds the key range
    /// of each drained segment, and `seq` is the new state's sequence number, after its writes:
    /// a drain advances no sequence number, so snapshots of the older state at that same
    /// sequence number may still read the drained keys. A compaction of a segment is not
    /// reported.
    fn mark_changed(&mut self, _seq: u64, _ranges: &[KeyRange<'_>]) {}
}

/// Borrowed key range passed to [`WriteObserver::mark_changed`].
///
/// Implements [`RangeBounds<[u8]>`] and [`ByteRangeBounds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyRange<'a> {
    /// Lower bound of the range.
    pub start: Bound<&'a [u8]>,
    /// Upper bound of the range.
    pub end: Bound<&'a [u8]>,
}

impl<'a> KeyRange<'a> {
    /// Returns an unbounded range covering the entire keyspace.
    #[inline]
    pub const fn all() -> Self {
        Self {
            start: Bound::Unbounded,
            end: Bound::Unbounded,
        }
    }

    pub(crate) fn from_bytes_range(range: &'a BytesRange) -> Self {
        Self {
            start: ByteRangeBounds::start_bound(range),
            end: ByteRangeBounds::end_bound(range),
        }
    }

    /// Returns `true` if `key` lies within this range.
    #[inline]
    pub fn contains(&self, key: &[u8]) -> bool {
        RangeBounds::contains(self, key)
    }

    /// Returns the lower bound key bytes, if bounded.
    #[inline]
    pub const fn start_key(&self) -> Option<&'a [u8]> {
        match self.start {
            Bound::Included(k) | Bound::Excluded(k) => Some(k),
            Bound::Unbounded => None,
        }
    }

    /// Returns the upper bound key bytes, if bounded.
    #[inline]
    pub const fn end_key(&self) -> Option<&'a [u8]> {
        match self.end {
            Bound::Included(k) | Bound::Excluded(k) => Some(k),
            Bound::Unbounded => None,
        }
    }
}

impl RangeBounds<[u8]> for KeyRange<'_> {
    #[inline]
    fn start_bound(&self) -> Bound<&[u8]> {
        self.start
    }

    #[inline]
    fn end_bound(&self) -> Bound<&[u8]> {
        self.end
    }
}

impl ByteRangeBounds for KeyRange<'_> {
    #[inline]
    fn start_bound(&self) -> Bound<&[u8]> {
        self.start
    }

    #[inline]
    fn end_bound(&self) -> Bound<&[u8]> {
        self.end
    }
}

/// Feeds every entry in `tables` with `entry.seq > after_seq` to `observer.write`, one
/// key-ordered batch per sequence number in ascending order. Returns the highest sequence number
/// fed, or `after_seq` when no entries match.
pub(crate) fn feed_tables_to_write_observer<T: std::borrow::Borrow<KVTable>>(
    observer: &mut dyn WriteObserver,
    tables: impl IntoIterator<Item = T>,
    after_seq: u64,
) -> u64 {
    let mut entries = Vec::new();
    for table in tables {
        let table = table.borrow();
        if table.last_seq().is_none_or(|last| last <= after_seq) {
            continue;
        }
        let mut iter = table.iter();
        while let Some(entry) = iter.next_sync() {
            if entry.seq > after_seq {
                entries.push(entry);
            }
        }
    }
    entries.sort_by(|a, b| a.seq.cmp(&b.seq).then_with(|| a.key.cmp(&b.key)));
    let mut last_seq = after_seq;
    let mut i = 0;
    while i < entries.len() {
        let seq = entries[i].seq;
        let mut j = i + 1;
        while j < entries.len() && entries[j].seq == seq {
            j += 1;
        }
        observer.write(seq, &entries[i..j]);
        last_seq = seq;
        i = j;
    }
    last_seq
}
