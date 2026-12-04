use crate::wal::slatedb::reader::SlateDbWalReaderOptions;
use {
    crate::{
        bytes_range::{ByteRangeBounds, BytesRange},
        clock::MonotonicClock,
        config::{CheckpointOptions, DbReaderOptions, ReadOptions, ScanOptions},
        db_cache::CacheTarget,
        db_cache_manager,
        db_common::extract_segment_prefix,
        db_reader_snapshot::{millis, DbReaderSnapshot, SnapshotRegistry},
        db_state::{collect_touched_segments, SsTableHandle, SsTableId},
        db_stats::DbStats,
        db_status::{ClosedResultWriter, DbStatus, DbStatusManager},
        dispatcher::{MessageHandler, MessageHandlerExecutor, MessageTickerDef},
        error::SlateDBError,
        manifest::{
            store::{ManifestStore, StoredManifest},
            Manifest, ManifestCore, VersionedManifest,
        },
        mem_table::{ImmutableMemtable, KVTable, WritableKVTable},
        merge_operator::MergeOperatorType,
        oracle::{DbReaderOracle, Oracle},
        prefix_extractor::PrefixExtractor,
        read_trace::ReadTrace,
        reader::{DbStateReader, Reader, ScanContext},
        sst_reader::SstIndex,
        tablestore::TableStore,
        types::KeyValue,
        utils::IdGenerator,
        wal::slatedb::store::WalTableStore,
        wal::WalReader as WalReaderTrait,
        wal_replay::{WalReplayIterator, WalReplayOptions},
        write_observer::{feed_tables_to_write_observer, KeyRange, WriteObserver},
        Checkpoint, DbCacheManagerOps, DbIterator, DbMetadataOps, DbReadOps,
    },
    async_trait::async_trait,
    bytes::Bytes,
    futures::stream::BoxStream,
    log::{info, warn},
    object_store::{path::Path, ObjectStore},
    parking_lot::RwLock,
    slatedb_common::{clock::SystemClock, DbRand},
    std::{
        collections::{BTreeSet, HashSet, VecDeque},
        ops::Sub,
        sync::{Arc, LazyLock},
    },
    tokio::{runtime::Handle, sync::oneshot},
    uuid::Uuid,
};

pub(crate) const DB_READER_TASK_NAME: &str = "manifest_poller";

/// Determines how a [`DbReader`] chooses and refreshes the database state it reads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DbReaderMode {
    /// Create and maintain checkpoints while following the latest database state.
    ///
    /// The reader will automatically create a checkpoint and refresh it periodically to ensure
    /// that the reader can continue to read the latest database state without being affected by
    /// garbage collection.
    #[default]
    ManagedCheckpoint,

    /// Remain pinned to the database state referenced by the supplied checkpoint.
    Checkpoint(Uuid),

    /// Follow the latest manifest without creating a checkpoint.
    ///
    /// This mode performs no object-store writes and provides no protection from garbage
    /// collection. Reads using an older manifest may fail if referenced objects are deleted.
    /// This mode is useful for read-only access to a database that is not being actively written
    /// to, for mirrored databases where manifest changes might not be allowed, or for readers
    /// that are willing to handle missing objects gracefully.
    FollowLatest,
}

/// Where a reader stops replaying the WAL when it builds its state.
///
/// This is only reached when replay is wanted at all; a reader configured with
/// [`DbReaderOptions::skip_wal_replay`] reads no WAL, which
/// [`WalReplayEnd::for_reader`] expresses as `None`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WalReplayEnd {
    /// Stop at the manifest's `next_wal_sst_id`, replaying exactly the WAL that
    /// the manifest itself records as durable.
    Manifest,

    /// Ask the configured WAL reader for the newest WAL file and replay through it,
    /// picking up writes made after the manifest was written.
    Latest,
}

impl WalReplayEnd {
    /// Returns `None` when the reader is configured to skip WAL replay, in which
    /// case it observes only the state recorded in the manifest (L0 and below).
    fn for_reader(mode: DbReaderMode, options: &DbReaderOptions) -> Option<Self> {
        if options.skip_wal_replay {
            return None;
        }
        Some(match mode {
            // A pinned checkpoint reads the state its manifest captured, so it
            // stops at that manifest's WAL boundary instead of following WAL
            // files written after the checkpoint was taken.
            DbReaderMode::Checkpoint(_) => Self::Manifest,
            DbReaderMode::ManagedCheckpoint | DbReaderMode::FollowLatest => Self::Latest,
        })
    }
}

/// Read-only interface for accessing a database from either
/// the latest persistent state or from an arbitrary checkpoint.
pub struct DbReader {
    inner: Arc<DbReaderInner>,
    task_executor: MessageHandlerExecutor,
    /// Sends messages to the manifest poller. `None` in [`DbReaderMode::Checkpoint`], which has
    /// no poller.
    poller: Option<async_channel::Sender<DbReaderMessage>>,
    /// Holds the observer for [`DbReaderMode::Checkpoint`], where no poller task exists.
    /// Dropped in [`DbReader::close`] or when the reader drops.
    checkpoint_observer: parking_lot::Mutex<Option<Box<dyn WriteObserver>>>,
}

pub(crate) struct DbReaderInner {
    manifest_store: Arc<ManifestStore>,
    table_store: Arc<TableStore>,
    wal_reader: Arc<dyn WalReaderTrait>,
    options: DbReaderOptions,
    mode: DbReaderMode,
    state: RwLock<Arc<ReaderState>>,
    system_clock: Arc<dyn SystemClock>,
    oracle: Arc<DbReaderOracle>,
    reader: Reader,
    status_manager: DbStatusManager,
    segment_extractor: Option<Arc<dyn PrefixExtractor>>,
    rand: Arc<DbRand>,
    /// Kept alive so the underlying `MetricsRecorder` is not dropped while
    /// metric handles in `DbStats` (and other stats structs) are still in use.
    /// See: https://github.com/slatedb/slatedb/issues/1469
    #[allow(dead_code)]
    recorder: slatedb_common::metrics::MetricsRecorderHelper,
    /// The live snapshots and the checkpoints they lease.
    pub(crate) snapshots: SnapshotRegistry,
}

#[derive(Debug)]
enum DbReaderMessage {
    PollManifest,
    /// Poll now, as the ticker would, and report whether the reader then holds a newer state
    /// than the state of version `since`.
    Refresh {
        since: StateVersion,
        reply: oneshot::Sender<Result<bool, SlateDBError>>,
    },
}

/// Identifies a reader state: its manifest id, last replayed WAL id and sequence number.
type StateVersion = (u64, u64, u64);

#[derive(Clone)]
pub(crate) struct ReaderState {
    manifest_id: u64,
    checkpoint: Option<Checkpoint>,
    manifest: Manifest,
    imm_memtable: VecDeque<Arc<ImmutableMemtable>>,
    last_wal_id: u64,
    last_remote_persisted_seq: u64,
}

impl ReaderState {
    /// The durable sequence number of this state: every row it holds is at or below it.
    pub(crate) fn seq(&self) -> u64 {
        self.last_remote_persisted_seq
            .max(self.manifest.core.last_l0_seq)
    }

    /// The checkpoint this state reads, if the reader has one.
    pub(crate) fn checkpoint(&self) -> Option<&Checkpoint> {
        self.checkpoint.as_ref()
    }

    /// Changes whenever the poller installs a newer manifest or newer replayed WAL data.
    fn version(&self) -> StateVersion {
        (self.manifest_id, self.last_wal_id, self.seq())
    }
}

static EMPTY_TABLE: LazyLock<Arc<KVTable>> = LazyLock::new(|| Arc::new(KVTable::new()));

impl DbStateReader for ReaderState {
    fn memtable(&self) -> Arc<KVTable> {
        Arc::clone(&EMPTY_TABLE)
    }

    fn imm_memtable(&self) -> &VecDeque<Arc<ImmutableMemtable>> {
        &self.imm_memtable
    }

    fn core(&self) -> &ManifestCore {
        &self.manifest.core
    }
}

impl From<&ReaderState> for VersionedManifest {
    fn from(state: &ReaderState) -> Self {
        Self::from_manifest(state.manifest_id, state.manifest.clone())
    }
}

impl DbReaderInner {
    async fn new(
        manifest_store: Arc<ManifestStore>,
        table_store: Arc<TableStore>,
        wal_store: Arc<WalTableStore>,
        wal_reader: Option<Arc<dyn WalReaderTrait>>,
        options: DbReaderOptions,
        mode: DbReaderMode,
        merge_operator: Option<MergeOperatorType>,
        segment_extractor: Option<Arc<dyn PrefixExtractor>>,
        system_clock: Arc<dyn SystemClock>,
        rand: Arc<DbRand>,
        recorder: slatedb_common::metrics::MetricsRecorderHelper,
        mut manifest: StoredManifest,
    ) -> Result<Self, SlateDBError> {
        let checkpoint =
            Self::get_or_create_checkpoint(&mut manifest, mode, &options, rand.clone()).await?;
        let (manifest_id, initial_manifest) = if let Some(checkpoint) = checkpoint.as_ref() {
            (
                checkpoint.manifest_id,
                manifest_store.read_manifest(checkpoint.manifest_id).await?,
            )
        } else {
            (manifest.id(), manifest.manifest().clone())
        };
        let status_manager = DbStatusManager::new_with_initial_values(
            initial_manifest.core.last_l0_seq,
            VersionedManifest::from_manifest(manifest_id, initial_manifest.clone()),
            BTreeSet::default(),
        );
        let wal_reader = wal_reader.unwrap_or_else(|| {
            Arc::new(
                crate::wal::slatedb::reader::SlateDbWalReader::new_with_status_manager(
                    wal_store,
                    &status_manager,
                    Arc::clone(&system_clock),
                    SlateDbWalReaderOptions::default(),
                ),
            )
        });

        let initial_state = Arc::new(
            Self::build_reader_state(
                checkpoint,
                manifest_id,
                initial_manifest,
                VecDeque::new(),
                WalReplayEnd::for_reader(mode, &options),
                Arc::clone(&table_store),
                wal_reader.as_ref(),
                &options,
                segment_extractor.as_ref(),
            )
            .await?,
        );

        let mono_clock = Arc::new(MonotonicClock::new(
            system_clock.clone(),
            initial_state.core().last_l0_clock_tick,
        ));

        let initial_durable_seq = initial_state
            .last_remote_persisted_seq
            .max(initial_state.core().last_l0_seq);
        status_manager.report_durable_seq(
            initial_state
                .last_remote_persisted_seq
                .max(initial_state.core().last_l0_seq),
        );
        status_manager.report_manifest_and_memtable_segments(
            VersionedManifest::from(initial_state.as_ref()),
            collect_touched_segments(initial_state.as_ref()),
        );
        let oracle = Arc::new(DbReaderOracle::new(
            initial_durable_seq,
            status_manager.clone(),
        ));

        let db_stats = DbStats::new(&recorder);

        let state = RwLock::new(initial_state);
        let reader = Reader::new(
            Arc::clone(&table_store),
            db_stats,
            Arc::clone(&mono_clock),
            oracle.clone(),
            merge_operator,
        );

        let inner = Self {
            manifest_store,
            table_store,
            wal_reader,
            options,
            mode,
            state,
            system_clock,
            oracle,
            reader,
            status_manager,
            segment_extractor,
            rand,
            recorder,
            snapshots: SnapshotRegistry::new(),
        };
        Ok(inner)
    }

    async fn get_or_create_checkpoint(
        manifest: &mut StoredManifest,
        mode: DbReaderMode,
        options: &DbReaderOptions,
        rand: Arc<DbRand>,
    ) -> Result<Option<Checkpoint>, SlateDBError> {
        match mode {
            DbReaderMode::Checkpoint(checkpoint_id) => Ok(Some(
                manifest
                    .db_state()
                    .find_checkpoint(checkpoint_id)
                    .ok_or(SlateDBError::CheckpointMissing(checkpoint_id))?
                    .clone(),
            )),
            DbReaderMode::ManagedCheckpoint => {
                let checkpoint_options = CheckpointOptions {
                    lifetime: Some(options.checkpoint_lifetime),
                    ..CheckpointOptions::default()
                };
                let checkpoint_id = rand.rng().gen_uuid();
                Ok(Some(
                    manifest
                        .write_checkpoint(checkpoint_id, &checkpoint_options)
                        .await?,
                ))
            }
            DbReaderMode::FollowLatest => Ok(None),
        }
    }

    async fn get_with_options<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<Bytes>, SlateDBError> {
        self.get_key_value_with_options(key, options)
            .await
            .map(|kv_opt| kv_opt.map(|kv| kv.value))
    }

    async fn get_key_value_with_options<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<KeyValue>, SlateDBError> {
        self.check_closed()?;
        let db_state = Arc::clone(&self.state.read());
        self.reader
            .get_key_value_with_options(key, options, db_state.as_ref(), None, None)
            .await
    }

    async fn scan_with_options(
        &self,
        range: BytesRange,
        options: &ScanOptions,
        prefix: Option<Bytes>,
    ) -> Result<DbIterator, SlateDBError> {
        self.check_closed()?;
        let db_state = Arc::clone(&self.state.read());
        self.reader
            .scan_with_options(
                range,
                options,
                ScanContext {
                    db_state: db_state.as_ref(),
                    write_batch_iter: None,
                    max_seq: None,
                    prefix,
                },
            )
            .await
    }

    /// Reads `key` in `state` at `seq`, for a snapshot.
    pub(crate) async fn get_key_value_at<K: AsRef<[u8]> + Send>(
        &self,
        state: &ReaderState,
        seq: u64,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<KeyValue>, SlateDBError> {
        self.reader
            .get_key_value_with_options(key, options, state, None, Some(seq))
            .await
    }

    /// Scans `range` in `state` at `seq`, for a snapshot.
    pub(crate) async fn scan_at(
        &self,
        state: &ReaderState,
        seq: u64,
        range: BytesRange,
        options: &ScanOptions,
        prefix: Option<Bytes>,
    ) -> Result<DbIterator, SlateDBError> {
        self.reader
            .scan_with_options(
                range,
                options,
                ScanContext {
                    db_state: state,
                    write_batch_iter: None,
                    max_seq: Some(seq),
                    prefix,
                },
            )
            .await
    }

    /// The current time in milliseconds since the Unix epoch, on the reader's clock.
    pub(crate) fn now_millis(&self) -> i64 {
        self.system_clock.now().timestamp_millis()
    }

    /// Takes a snapshot of the current state. Waits while the poller removes the checkpoint of
    /// the current state, which ends when the poller installs the state on the new checkpoint.
    async fn snapshot(self: &Arc<Self>) -> Result<DbReaderSnapshot, SlateDBError> {
        let lease = self.mode == DbReaderMode::ManagedCheckpoint;
        loop {
            self.check_closed()?;
            match self
                .snapshots
                .register(|| Arc::clone(&self.state.read()), lease)
            {
                Ok((state, lease)) => {
                    return Ok(DbReaderSnapshot::new(Arc::clone(self), state, lease));
                }
                Err(mut replaced) => {
                    // The registry's sender lives as long as `self`.
                    let _ = replaced.changed().await;
                }
            }
        }
    }

    fn should_reestablish_checkpoint(&self, latest: &ManifestCore) -> bool {
        let read_guard = self.state.read();
        let current_state = read_guard.core();
        latest.tree.last_compacted_l0_sst_view_id
            != current_state.tree.last_compacted_l0_sst_view_id
            || latest.last_l0_seq > current_state.last_l0_seq
            || latest.tree.compacted != current_state.tree.compacted
            // RFC-0024: segment-only progress (per-segment compactions,
            // drains, segment-set changes) is invisible to the root-tree
            // diff above. Structural equality on `Segment` covers each
            // segment's tree state, so any change retires the snapshot.
            || latest.segments != current_state.segments
    }

    /// Replaces the reader's checkpoint with one on the latest manifest, and installs the state
    /// on the new checkpoint.
    ///
    /// If live snapshots lease the current checkpoint, the reader adds the new checkpoint and
    /// keeps the current one for them. Otherwise it removes the current one in the same manifest
    /// write, as a reader without snapshots always does. Snapshots taken meanwhile wait for the
    /// new state.
    async fn replace_and_reestablish_checkpoint(
        &self,
        stored_manifest: &mut StoredManifest,
        write_observer: Option<&mut dyn WriteObserver>,
    ) -> Result<(), SlateDBError> {
        let current_checkpoint_id = self
            .state
            .read()
            .checkpoint
            .as_ref()
            .expect("managed reader must have a checkpoint")
            .id;
        let keep = self.snapshots.begin_replace(current_checkpoint_id);
        let mut replacement = Replacement {
            snapshots: &self.snapshots,
            old: current_checkpoint_id,
            keep,
            installed: false,
        };
        let checkpoint = self
            .replace_checkpoint(stored_manifest, current_checkpoint_id, keep)
            .await?;
        self.reestablish_checkpoint(checkpoint, write_observer)
            .await?;
        replacement.installed = true;
        Ok(())
    }

    async fn replace_checkpoint(
        &self,
        stored_manifest: &mut StoredManifest,
        current_checkpoint_id: Uuid,
        keep_current: bool,
    ) -> Result<Checkpoint, SlateDBError> {
        let options = CheckpointOptions {
            lifetime: Some(self.options.checkpoint_lifetime),
            ..CheckpointOptions::default()
        };
        let new_checkpoint_id = self.rand.rng().gen_uuid();
        if keep_current {
            stored_manifest
                .write_checkpoint(new_checkpoint_id, &options)
                .await
        } else {
            stored_manifest
                .replace_checkpoint(current_checkpoint_id, new_checkpoint_id, &options)
                .await
        }
    }

    async fn reestablish_checkpoint(
        &self,
        checkpoint: Checkpoint,
        write_observer: Option<&mut dyn WriteObserver>,
    ) -> Result<(), SlateDBError> {
        let new_state = self.rebuild_checkpoint_state(checkpoint).await?;
        self.install_state(new_state, write_observer);
        Ok(())
    }

    fn install_state(
        &self,
        new_state: ReaderState,
        write_observer: Option<&mut dyn WriteObserver>,
    ) {
        self.publish_state(new_state, true, write_observer);
    }

    fn publish_state(
        &self,
        new_state: ReaderState,
        report_manifest: bool,
        write_observer: Option<&mut dyn WriteObserver>,
    ) {
        let final_seq = new_state.seq();
        let versioned_manifest = report_manifest.then(|| VersionedManifest::from(&new_state));
        let touched_segments = collect_touched_segments(&new_state);
        if let Some(observer) = write_observer {
            self.feed_write_observer(&new_state, observer);
        }
        // Install the new state and advance the oracle under the same write lock, so no reader
        // can observe `last_committed_seq() == final_seq` while still reading the older state.
        // `feed_write_observer` above takes `self.state.read()`, so it must run before this.
        let mut write_guard = self.state.write();
        *write_guard = Arc::new(new_state);
        self.oracle.advance_durable_seq(final_seq);
        drop(write_guard);
        if let Some(versioned_manifest) = versioned_manifest {
            self.status_manager
                .report_manifest_and_memtable_segments(versioned_manifest, touched_segments);
        } else {
            self.status_manager
                .report_memtable_segments(touched_segments);
        }
    }

    fn feed_write_observer(&self, new_state: &ReaderState, observer: &mut dyn WriteObserver) {
        let prev_state = Arc::clone(&self.state.read());
        let mut prev_seq = self.oracle.last_committed_seq();
        let new_l0_seq = new_state.core().last_l0_seq;
        let drained = drained_segments(prev_state.core(), new_state.core());
        let mut marked_all = false;
        if new_l0_seq > prev_seq {
            match unreplayed_l0_ranges(prev_state.core(), new_state.core(), &drained) {
                Some(owned) => {
                    let ranges: Vec<KeyRange<'_>> =
                        owned.iter().map(KeyRange::from_bytes_range).collect();
                    observer.mark_changed(new_l0_seq, &ranges);
                }
                None => {
                    observer.mark_changed(new_l0_seq, &[KeyRange::all()]);
                    marked_all = true;
                }
            }
            prev_seq = new_l0_seq;
        }
        let last_written = feed_tables_to_write_observer(
            observer,
            new_state.imm_memtable.iter().map(|t| t.table()),
            prev_seq,
        );
        let final_seq = new_state.seq();
        if final_seq > last_written {
            observer.write(final_seq, &[]);
        }
        // A drain takes keys away without a write and without advancing the sequence number:
        // mark the drained segments changed at the new state's sequence number, the newest the
        // observer has seen.
        if !drained.is_empty() && !marked_all {
            let owned: Vec<BytesRange> = drained
                .iter()
                .map(|prefix| BytesRange::from_prefix(prefix))
                .collect();
            let ranges: Vec<KeyRange<'_>> = owned.iter().map(KeyRange::from_bytes_range).collect();
            observer.mark_changed(final_seq.max(last_written), &ranges);
        }
    }

    async fn maybe_replay_new_wals(
        &self,
        write_observer: Option<&mut dyn WriteObserver>,
    ) -> Result<(), SlateDBError> {
        if self.options.skip_wal_replay {
            return Ok(());
        }
        let current_state = Arc::clone(&self.state.read());
        let mut imm_memtable = current_state.imm_memtable().clone();
        let (last_wal_id, last_committed_seq) = Self::replay_wal_into(
            Arc::clone(&self.table_store),
            self.wal_reader.as_ref(),
            &self.options,
            current_state.core(),
            &mut imm_memtable,
            WalReplayEnd::Latest,
            self.segment_extractor.as_ref(),
        )
        .await?;

        if last_wal_id > current_state.last_wal_id {
            self.publish_state(
                ReaderState {
                    manifest_id: current_state.manifest_id,
                    checkpoint: current_state.checkpoint.clone(),
                    manifest: current_state.manifest.clone(),
                    imm_memtable,
                    last_wal_id,
                    last_remote_persisted_seq: last_committed_seq,
                },
                false,
                write_observer,
            );
        }
        Ok(())
    }

    async fn rebuild_checkpoint_state(
        &self,
        new_checkpoint: Checkpoint,
    ) -> Result<ReaderState, SlateDBError> {
        let manifest_id = new_checkpoint.manifest_id;
        let manifest = self.manifest_store.read_manifest(manifest_id).await?;
        self.rebuild_state(Some(new_checkpoint), manifest_id, manifest)
            .await
    }

    async fn rebuild_state(
        &self,
        checkpoint: Option<Checkpoint>,
        manifest_id: u64,
        manifest: Manifest,
    ) -> Result<ReaderState, SlateDBError> {
        let prior = self.state.read().clone();
        let mut imm_memtable = VecDeque::new();

        for table in prior.imm_memtable.iter() {
            let table_meta = table.table().metadata();
            if table_meta.last_seq <= manifest.core.last_l0_seq {
                // Skip since the entire table is older than L0+.
                continue;
            } else if table_meta.first_seq > manifest.core.last_l0_seq {
                // Keep the entire table since all rows are newer than L0+.
                imm_memtable.push_back(Arc::clone(table));
            } else {
                // The table has some rows that are newer than L0+ and some that are older. This
                // happens when the table spans multiple WAL files. Some of those WAL files can
                // have sequence numbers < manifest.core.last_l0_seq, while others have sequence
                // numbers > manifest.core.last_l0_seq. Retain only those that are more recent
                // than the manifest's last L0 sequence number.
                let filtered_table = table.filter_after_seq(
                    manifest.core.last_l0_seq,
                    self.segment_extractor.as_deref(),
                )?;
                // Push to the back because we are iterating prior from newest to oldest, and we
                // want the imm memtables in checkpoint state to be ordered the same way.
                imm_memtable.push_back(Arc::new(filtered_table));
            }
        }

        Self::build_reader_state(
            checkpoint,
            manifest_id,
            manifest,
            imm_memtable,
            WalReplayEnd::for_reader(self.mode, &self.options),
            Arc::clone(&self.table_store),
            self.wal_reader.as_ref(),
            &self.options,
            self.segment_extractor.as_ref(),
        )
        .await
    }

    async fn build_reader_state(
        checkpoint: Option<Checkpoint>,
        manifest_id: u64,
        manifest: Manifest,
        mut imm_memtable: VecDeque<Arc<ImmutableMemtable>>,
        replay_wals: Option<WalReplayEnd>,
        table_store: Arc<TableStore>,
        wal_reader: &dyn WalReaderTrait,
        options: &DbReaderOptions,
        segment_extractor: Option<&Arc<dyn PrefixExtractor>>,
    ) -> Result<ReaderState, SlateDBError> {
        let (last_wal_id, last_committed_seq) = match replay_wals {
            Some(replay_end) => {
                Self::replay_wal_into(
                    Arc::clone(&table_store),
                    wal_reader,
                    options,
                    &manifest.core,
                    &mut imm_memtable,
                    replay_end,
                    segment_extractor,
                )
                .await?
            }
            // Skipping replay reads no WAL at all: the reader stays at the
            // watermark it has already reached (the most recently read manifest)
            None => Self::replayed_watermark(&manifest.core, &imm_memtable),
        };

        Ok(ReaderState {
            manifest_id,
            checkpoint,
            manifest,
            imm_memtable,
            last_wal_id,
            last_remote_persisted_seq: last_committed_seq,
        })
    }

    async fn refresh_latest_manifest(
        &self,
        write_observer: Option<&mut dyn WriteObserver>,
    ) -> Result<(), SlateDBError> {
        let latest_manifest = self.manifest_store.read_latest_manifest().await?;
        self.apply_latest_manifest(latest_manifest, write_observer)
            .await
    }

    async fn apply_latest_manifest(
        &self,
        latest_manifest: VersionedManifest,
        write_observer: Option<&mut dyn WriteObserver>,
    ) -> Result<(), SlateDBError> {
        let manifest_id = latest_manifest.id;
        if manifest_id <= self.state.read().manifest_id {
            return self.maybe_replay_new_wals(write_observer).await;
        }

        let new_state = self
            .rebuild_state(None, manifest_id, latest_manifest.manifest)
            .await?;
        self.install_state(new_state, write_observer);
        info!("refreshed reader to latest manifest [manifest_id={manifest_id}]");
        Ok(())
    }

    async fn maybe_refresh_checkpoint(
        &self,
        stored_manifest: &mut StoredManifest,
        write_observer: Option<&mut dyn WriteObserver>,
    ) -> Result<(), SlateDBError> {
        let checkpoint = self
            .state
            .read()
            .checkpoint
            .clone()
            .expect("managed reader must have a checkpoint");
        let half_lifetime = self
            .options
            .checkpoint_lifetime
            .checked_div(2)
            .expect("Failed to divide checkpoint lifetime");
        let refresh_deadline = checkpoint
            .expire_time
            .expect("Expected checkpoint expiration time to be set")
            .sub(half_lifetime);
        if self.system_clock.now() > refresh_deadline {
            let refreshed_checkpoint = match stored_manifest
                .refresh_checkpoint(checkpoint.id, self.options.checkpoint_lifetime)
                .await
            {
                Ok(refreshed_checkpoint) => refreshed_checkpoint,
                Err(SlateDBError::CheckpointMissing(id)) => {
                    // Our self-established checkpoint lapsed (e.g. a stalled poll tick
                    // outlived the lease during an object-store outage) and the writer's
                    // GC reaped it. Re-establish a fresh checkpoint against the latest
                    // manifest instead of failing the reader permanently.
                    warn!("reader checkpoint missing, re-establishing [checkpoint_id={id}]");
                    // The snapshots of the lost checkpoint's state fail their reads from now on.
                    self.snapshots.lapse(id);
                    return self
                        .replace_and_reestablish_checkpoint(stored_manifest, write_observer)
                        .await;
                }
                Err(e) => return Err(e),
            };
            self.snapshots
                .extend(checkpoint.id, refreshed_checkpoint.expire_time);

            // Update our local checkpoint copy so we know the latest expiration time
            // and can calculate future refresh deadlines correctly.
            {
                let mut write_guard = self.state.write();
                let current_state = write_guard.as_ref();
                // Defensively, only update checkpoint if the id and expiry still match.
                if current_state
                    .checkpoint
                    .as_ref()
                    .is_some_and(|current_checkpoint| {
                        current_checkpoint.id == checkpoint.id
                            && current_checkpoint.expire_time == checkpoint.expire_time
                    })
                {
                    let mut updated_state = current_state.clone();
                    updated_state.checkpoint = Some(refreshed_checkpoint.clone());
                    *write_guard = Arc::new(updated_state);
                }
            }

            info!(
                "refreshed checkpoint [checkpoint_id={}, expire_time={:?}]",
                checkpoint.id, refreshed_checkpoint.expire_time
            )
        }
        Ok(())
    }

    /// Refreshes the kept checkpoints that live snapshots lease, at half their lifetime as the
    /// reader's own, and deletes those that no snapshot leases any more. One manifest write for
    /// all of them. Does nothing when the reader keeps no checkpoint.
    async fn maintain_retained_checkpoints(
        &self,
        stored_manifest: &mut StoredManifest,
    ) -> Result<(), SlateDBError> {
        let half_lifetime = self
            .options
            .checkpoint_lifetime
            .checked_div(2)
            .expect("Failed to divide checkpoint lifetime");
        let now = self.system_clock.now();
        let plan = self.snapshots.plan_retained(
            stored_manifest.db_state(),
            millis(Some(now + half_lifetime)),
        );
        if plan.is_empty() {
            return Ok(());
        }
        stored_manifest
            .update_checkpoints(
                &plan.delete,
                &plan.refresh,
                self.options.checkpoint_lifetime,
            )
            .await?;
        for id in &plan.refresh {
            match stored_manifest.db_state().find_checkpoint(*id) {
                Some(checkpoint) => self.snapshots.extend(*id, checkpoint.expire_time),
                None => self.snapshots.lapse(*id),
            }
        }
        info!(
            "maintained kept reader checkpoints [deleted={:?}, refreshed={:?}]",
            plan.delete, plan.refresh
        );
        Ok(())
    }

    fn spawn_manifest_poller(
        self: &Arc<Self>,
        task_executor: &MessageHandlerExecutor,
        write_observer: Option<Box<dyn WriteObserver>>,
    ) -> Result<async_channel::Sender<DbReaderMessage>, SlateDBError> {
        let poller = ManifestPoller {
            inner: Arc::clone(self),
            write_observer,
        };
        // The sender carries on-demand refreshes (`DbReader::refresh`); the ticker drives the
        // periodic polls.
        let (tx, rx) = async_channel::unbounded();
        let result = task_executor.add_handler(
            DB_READER_TASK_NAME.to_string(),
            Box::new(poller),
            rx,
            &Handle::current(),
        );
        task_executor.monitor_on(&Handle::current())?;
        result.map(|()| tx)
    }

    /// The `(last replayed WAL id, last committed seq)` the reader has already
    /// reached: the watermark of the most recently replayed table, or the
    /// manifest's own boundary when nothing has been replayed into `tables`.
    fn replayed_watermark(
        core: &ManifestCore,
        tables: &VecDeque<Arc<ImmutableMemtable>>,
    ) -> (u64, u64) {
        match tables.front() {
            Some(latest_replayed_table) => (
                latest_replayed_table.recent_flushed_wal_id(),
                latest_replayed_table.table().last_seq().unwrap_or(0),
            ),
            None => (core.replay_after_wal_id, core.last_l0_seq),
        }
    }

    async fn replay_wal_into(
        table_store: Arc<TableStore>,
        wal_reader: &dyn WalReaderTrait,
        reader_options: &DbReaderOptions,
        core: &ManifestCore,
        into_tables: &mut VecDeque<Arc<ImmutableMemtable>>,
        replay_end: WalReplayEnd,
        segment_extractor: Option<&Arc<dyn PrefixExtractor>>,
    ) -> Result<(u64, u64), SlateDBError> {
        let (mut replay_after_wal_id, mut last_committed_seq) =
            Self::replayed_watermark(core, into_tables);
        let wal_id_start = replay_after_wal_id
            .checked_add(1)
            .ok_or(SlateDBError::InvalidDBState)?;
        let wal_id_end = match replay_end {
            WalReplayEnd::Manifest => core.next_wal_sst_id,
            WalReplayEnd::Latest => wal_reader
                .last_wal_file_id(replay_after_wal_id)
                .await?
                .checked_add(1)
                .ok_or(SlateDBError::InvalidDBState)?,
        };
        if wal_id_start >= wal_id_end {
            return Ok((replay_after_wal_id, last_committed_seq));
        }

        let replay_options = WalReplayOptions {
            max_memtable_bytes: reader_options.max_memtable_bytes as usize,
            // Skip entries that we already have in `imm_memtable` (that might be above
            // last_l0_seq).
            min_seq: Some(last_committed_seq),
        };

        let wal_iter = wal_reader
            .iterator((wal_id_start..wal_id_end).into())
            .await?;
        let mut replay_iter = WalReplayIterator::for_wal_iterator(
            wal_iter,
            core,
            replay_options,
            Arc::clone(&table_store),
        )?;

        while let Some(replayed_table) = match replay_iter.next().await {
            Ok(Some(replayed_table)) => Some(replayed_table),
            Ok(None) => None,
            Err(SlateDBError::WalTruncated(_)) => None,
            Err(err) => return Err(err),
        } {
            // `last_wal_id` is a conservative watermark: a table that ends mid-file
            // is tagged with the last fully replayed WAL ID, which may equal the
            // watermark of the previous table.
            assert!(replayed_table.last_wal_id >= replay_after_wal_id);
            replay_after_wal_id = replayed_table.last_wal_id;
            if !replayed_table.table.is_empty() && replayed_table.last_seq > last_committed_seq {
                let first_seq = replayed_table
                    .table
                    .table()
                    .first_seq()
                    .expect("expected first_seq on non-empty table");
                // The entire table should be newer than the last committed seq, since we filtered
                // out entries <= last_committed_seq when creating the replay iterator.
                assert!(first_seq > last_committed_seq);
                last_committed_seq = replayed_table.last_seq;
                if let Some(extractor) = segment_extractor {
                    Self::record_replayed_touched_segments(
                        extractor.as_ref(),
                        &replayed_table.table,
                    )?;
                }
                let imm_memtable =
                    ImmutableMemtable::new(replayed_table.table, replayed_table.last_wal_id);
                into_tables.push_front(Arc::new(imm_memtable));
            }
        }

        Ok((replay_after_wal_id, last_committed_seq))
    }

    /// Re-derive each replayed entry's segment prefix (RFC-0024) and record the
    /// table's touched-segment set, mirroring the writer's replay path. Durable
    /// WAL entries were validated when accepted, so the antichain check is not
    /// re-run; an empty/absent prefix under the configured extractor remains a
    /// hard error.
    fn record_replayed_touched_segments(
        extractor: &dyn PrefixExtractor,
        table: &WritableKVTable,
    ) -> Result<(), SlateDBError> {
        let mut touched_segments: BTreeSet<Bytes> = BTreeSet::new();
        let mut iter = table.table().iter();
        while let Some(entry) = iter.next_sync() {
            touched_segments.insert(extract_segment_prefix(extractor, &entry.key)?);
        }
        table.record_touched_segments(touched_segments);
        Ok(())
    }

    /// Returns the latest database status.
    ///
    /// This is a snapshot of the current state and will not update automatically.
    /// Use [`subscribe`](DbReader::subscribe) to receive real-time updates.
    pub(crate) fn status(&self) -> DbStatus {
        self.status_manager.status()
    }

    /// Returns an error if the reader has been closed.
    ///
    /// ## Returns
    /// - `Ok(())` if the reader is still open.
    /// - `Err(SlateDBError::Closed)` if the reader was closed successfully (state.result_reader()
    ///   returns Ok(())).
    /// - `Err(e)` if the reader was closed with an error, where `e` is the error
    ///   (state.result_reader() returns Err(e)).
    pub(crate) fn check_closed(&self) -> Result<(), SlateDBError> {
        let closed_result_reader = self.status_manager.result_reader();
        if let Some(result) = closed_result_reader.read() {
            return match result {
                Ok(()) => Err(SlateDBError::Closed),
                Err(e) => Err(e),
            };
        }
        Ok(())
    }
}

/// The prefixes of the segments whose keys `new` dropped without rewriting them: an RFC 0024
/// drain took L0 SSTs or sorted runs out of them, and they hold no sorted run that `prev` did not
/// hold as is. A compaction of a segment always adds a sorted run or changes one (even when it
/// writes nothing, or moves SSTs without rewriting them), so it is never taken for a drain.
///
/// A drain and a compaction of the same segment between `prev` and `new` look like a
/// compaction: the segment is not listed.
fn drained_segments(prev: &ManifestCore, new: &ManifestCore) -> Vec<Bytes> {
    let mut drained = Vec::new();
    for prev_seg in &prev.segments {
        let prev_tree = prev_seg.tree.as_ref();
        let new_tree = new
            .segments
            .iter()
            .find(|s| s.prefix == prev_seg.prefix)
            .map(|s| s.tree.as_ref());
        let (new_l0, new_runs) = match new_tree {
            Some(new_tree) if std::ptr::eq(new_tree, prev_tree) => continue,
            Some(new_tree) => (Some(&new_tree.l0), new_tree.compacted.as_slice()),
            None => (None, &[][..]),
        };
        if !new_runs.iter().all(|run| prev_tree.compacted.contains(run)) {
            continue;
        }
        let new_l0_ids: HashSet<ulid::Ulid> =
            new_l0.into_iter().flatten().map(|view| view.id).collect();
        let lost_l0 = prev_tree
            .l0
            .iter()
            .any(|view| !new_l0_ids.contains(&view.id));
        let lost_runs = prev_tree.compacted.len() > new_runs.len();
        if lost_l0 || lost_runs {
            drained.push(prev_seg.prefix.clone());
        }
    }
    drained
}

/// The key ranges of the L0 SSTs in `new` that the reader did not replay from `prev`'s state,
/// or `None` if it cannot isolate them: a compaction may have moved some of them out of L0.
/// Segments in `drained` ([`drained_segments`]) gained no sorted run, so their new L0 SSTs are
/// still listed, and the ones drained are gone with the rest of the segment.
fn unreplayed_l0_ranges(
    prev: &ManifestCore,
    new: &ManifestCore,
    drained: &[Bytes],
) -> Option<Vec<BytesRange>> {
    if new.tree.last_compacted_l0_sst_view_id != prev.tree.last_compacted_l0_sst_view_id
        || new.tree.compacted != prev.tree.compacted
    {
        return None;
    }
    for prev_seg in prev
        .segments
        .iter()
        .filter(|s| !drained.contains(&s.prefix))
    {
        let new_seg = new.segments.iter().find(|s| s.prefix == prev_seg.prefix)?;
        if new_seg.tree.last_compacted_l0_sst_view_id != prev_seg.tree.last_compacted_l0_sst_view_id
            || new_seg.tree.compacted != prev_seg.tree.compacted
        {
            return None;
        }
    }
    for new_seg in &new.segments {
        if !prev.segments.iter().any(|s| s.prefix == new_seg.prefix)
            && (!new_seg.tree.compacted.is_empty()
                || new_seg.tree.last_compacted_l0_sst_view_id.is_some())
        {
            return None;
        }
    }

    let prev_ids: HashSet<ulid::Ulid> = prev
        .tree
        .l0
        .iter()
        .chain(prev.segments.iter().flat_map(|s| s.tree.l0.iter()))
        .map(|v| v.id)
        .collect();

    let mut ranges = Vec::new();
    for view in new
        .tree
        .l0
        .iter()
        .chain(new.segments.iter().flat_map(|s| s.tree.l0.iter()))
    {
        if !prev_ids.contains(&view.id) {
            let range = view.compacted_effective_range();
            if !range.non_empty() {
                return None;
            }
            ranges.push(range.clone());
        }
    }
    (!ranges.is_empty()).then_some(ranges)
}

struct ManifestPoller {
    inner: Arc<DbReaderInner>,
    write_observer: Option<Box<dyn WriteObserver>>,
}

#[async_trait]
impl MessageHandler<DbReaderMessage> for ManifestPoller {
    fn tickers(&mut self) -> Vec<MessageTickerDef<DbReaderMessage>> {
        vec![MessageTickerDef::new(
            self.inner.options.manifest_poll_interval,
            Box::new(|| DbReaderMessage::PollManifest),
        )]
    }

    async fn handle(&mut self, message: DbReaderMessage) -> Result<(), SlateDBError> {
        match message {
            DbReaderMessage::PollManifest => match self.poll().await {
                // A reader without a checkpoint keeps its last good state.
                Err(error) if self.inner.mode == DbReaderMode::FollowLatest => {
                    warn!("failed to refresh reader to latest manifest [error={error:?}]");
                    Ok(())
                }
                result => result,
            },
            DbReaderMessage::Refresh { since, reply } => {
                let result = self.poll().await;
                let changed = since != self.inner.state.read().version();
                // The caller may have stopped waiting.
                let _ = reply.send(result.clone().map(|()| changed));
                match result {
                    // As on a tick: the error ends the poller, except without a checkpoint.
                    Err(error) if self.inner.mode == DbReaderMode::FollowLatest => {
                        warn!("failed to refresh reader to latest manifest [error={error:?}]");
                        Ok(())
                    }
                    result => result,
                }
            }
        }
    }

    async fn cleanup(
        &mut self,
        _messages: BoxStream<'async_trait, DbReaderMessage>,
        _result: Result<(), SlateDBError>,
    ) -> Result<(), SlateDBError> {
        // Drop the observer as soon as the poller stops so its Drop hook runs on close or error.
        self.write_observer.take();
        if self.inner.mode != DbReaderMode::ManagedCheckpoint {
            return Ok(());
        }
        let mut manifest = StoredManifest::load(
            Arc::clone(&self.inner.manifest_store),
            self.inner.system_clock.clone(),
        )
        .await?;
        let checkpoint_id = self
            .inner
            .state
            .read()
            .checkpoint
            .as_ref()
            .expect("managed reader must have a checkpoint")
            .id;
        let retained = self.inner.snapshots.retained();
        info!(
            "deleting reader established checkpoint for shutdown [checkpoint_id={}, kept={:?}]",
            checkpoint_id, retained
        );
        if retained.is_empty() {
            manifest.delete_checkpoint(checkpoint_id).await?;
            return Ok(());
        }
        // The checkpoints kept for live snapshots go too, in the same write: the snapshots of a
        // closed reader fail their reads.
        let mut delete = retained;
        delete.push(checkpoint_id);
        manifest
            .update_checkpoints(&delete, &[], self.inner.options.checkpoint_lifetime)
            .await
    }
}

impl ManifestPoller {
    /// One poll: what a tick of the poller does, and what [`DbReader::refresh`] asks for.
    async fn poll(&mut self) -> Result<(), SlateDBError> {
        match self.inner.mode {
            DbReaderMode::ManagedCheckpoint => {
                let mut manifest = StoredManifest::load(
                    Arc::clone(&self.inner.manifest_store),
                    self.inner.system_clock.clone(),
                )
                .await?;
                // Before any write of this poll: a lease on a checkpoint that this manifest lacks
                // lost its protection.
                self.inner.snapshots.lapse_missing(manifest.db_state());

                let latest_manifest = manifest.manifest();
                if self
                    .inner
                    .should_reestablish_checkpoint(&latest_manifest.core)
                {
                    self.inner
                        .replace_and_reestablish_checkpoint(
                            &mut manifest,
                            self.write_observer.as_deref_mut(),
                        )
                        .await?;
                } else {
                    self.inner
                        .maybe_replay_new_wals(self.write_observer.as_deref_mut())
                        .await?;
                }

                self.inner
                    .maybe_refresh_checkpoint(&mut manifest, self.write_observer.as_deref_mut())
                    .await?;
                self.inner
                    .maintain_retained_checkpoints(&mut manifest)
                    .await
            }
            DbReaderMode::FollowLatest => {
                self.inner
                    .refresh_latest_manifest(self.write_observer.as_deref_mut())
                    .await
            }
            // No polling is needed for a pinned checkpoint, so we just return Ok(()).
            DbReaderMode::Checkpoint(_) => Ok(()),
        }
    }
}

/// Ends a checkpoint replacement in the snapshot registry, also when it fails.
struct Replacement<'a> {
    snapshots: &'a SnapshotRegistry,
    old: Uuid,
    keep: bool,
    installed: bool,
}

impl Drop for Replacement<'_> {
    fn drop(&mut self) {
        self.snapshots
            .finish_replace(self.old, self.keep, self.installed);
    }
}

impl DbReader {
    fn validate_options(mode: DbReaderMode, options: &DbReaderOptions) -> Result<(), SlateDBError> {
        if mode != DbReaderMode::ManagedCheckpoint {
            return Ok(());
        }
        if options.checkpoint_lifetime.as_millis() < 1000 {
            return Err(SlateDBError::InvalidCheckpointLifetime(
                options.checkpoint_lifetime,
            ));
        }

        let double_poll_interval = options.manifest_poll_interval.checked_mul(2).ok_or(
            SlateDBError::InvalidManifestPollInterval(options.manifest_poll_interval),
        )?;
        if options.checkpoint_lifetime < double_poll_interval {
            return Err(SlateDBError::CheckpointLifetimeTooShort {
                lifetime: options.checkpoint_lifetime,
                interval: double_poll_interval,
            });
        }
        Ok(())
    }

    /// Creates a database reader that can read the contents of a database (but cannot write any
    /// data). [`DbReaderMode`] controls whether the reader manages a checkpoint, remains pinned to
    /// a supplied checkpoint, or follows the latest manifest without garbage-collection
    /// protection.
    pub async fn open<P: Into<Path>>(
        path: P,
        object_store: Arc<dyn ObjectStore>,
        mode: DbReaderMode,
        options: DbReaderOptions,
    ) -> Result<Self, crate::Error> {
        // Use the builder API internally
        Self::builder(path, object_store)
            .with_options(options)
            .with_reader_mode(mode)
            .build()
            .await
    }

    /// Creates a new builder for a database reader at the given path.
    ///
    /// # Arguments
    ///
    /// * `path` - The path to the database.
    /// * `object_store` - The object store to use.
    ///
    /// # Returns
    ///
    /// A `DbReaderBuilder` that can be used to configure and build a `DbReader`.
    ///
    /// # Examples
    ///
    /// ```
    /// use {
    ///     slatedb::{
    ///         object_store::{memory::InMemory, ObjectStore},
    ///         Db, DbReader, Error,
    ///     },
    ///     std::sync::Arc,
    /// };
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     // First create a database
    ///     let db = Db::open("test_db", Arc::clone(&object_store)).await?;
    ///     db.close().await?;
    ///     // Then open a reader
    ///     let reader = DbReader::builder("test_db", object_store).build().await?;
    ///     Ok(())
    /// }
    /// ```
    pub fn builder<P: Into<Path>>(
        path: P,
        object_store: Arc<dyn ObjectStore>,
    ) -> crate::db::builder::DbReaderBuilder<P> {
        crate::db::builder::DbReaderBuilder::new(path, object_store)
    }

    pub(crate) async fn open_internal(
        manifest_store: Arc<ManifestStore>,
        table_store: Arc<TableStore>,
        wal_store: Arc<WalTableStore>,
        mode: DbReaderMode,
        wal_reader: Option<Arc<dyn WalReaderTrait>>,
        merge_operator: Option<MergeOperatorType>,
        segment_extractor: Option<Arc<dyn PrefixExtractor>>,
        options: DbReaderOptions,
        system_clock: Arc<dyn SystemClock>,
        rand: Arc<DbRand>,
        recorder: slatedb_common::metrics::MetricsRecorderHelper,
        mut write_observer: Option<Box<dyn WriteObserver>>,
    ) -> Result<Self, SlateDBError> {
        Self::validate_options(mode, &options)?;

        let manifest =
            StoredManifest::load(Arc::clone(&manifest_store), system_clock.clone()).await?;
        if !manifest.db_state().initialized {
            return Err(SlateDBError::InvalidDBState);
        }

        manifest
            .db_state()
            .validate_extractor_configuration(segment_extractor.as_deref())?;

        let inner = Arc::new(
            DbReaderInner::new(
                manifest_store,
                table_store,
                wal_store,
                wal_reader,
                options,
                mode,
                merge_operator,
                segment_extractor,
                system_clock.clone(),
                rand,
                recorder,
                manifest,
            )
            .await?,
        );
        if let Some(observer) = write_observer.as_deref_mut() {
            let initial_state = Arc::clone(&inner.state.read());
            let last_l0_seq = initial_state.core().last_l0_seq;
            let initial_seq = initial_state.seq();
            observer.open(last_l0_seq);
            let last_written = feed_tables_to_write_observer(
                observer,
                initial_state.imm_memtable.iter().map(|t| t.table()),
                last_l0_seq,
            );
            if initial_seq > last_written {
                observer.write(initial_seq, &[]);
            }
        }
        let task_executor = MessageHandlerExecutor::new(
            Arc::new(inner.status_manager.clone()),
            system_clock.clone(),
        );

        let (poller, checkpoint_observer) = if matches!(mode, DbReaderMode::Checkpoint(_)) {
            (None, parking_lot::Mutex::new(write_observer))
        } else {
            (
                Some(inner.spawn_manifest_poller(&task_executor, write_observer)?),
                parking_lot::Mutex::new(None),
            )
        };

        Ok(Self {
            inner,
            task_executor,
            poller,
            checkpoint_observer,
        })
    }

    /// Create a snapshot of the reader's current state.
    ///
    /// The snapshot reads the state that the reader holds now, at that state's durable sequence
    /// number ([`DbReaderSnapshot::seq`]). Later polls do not change what it reads. See
    /// [`DbReaderSnapshot`] for what protects its files from garbage collection.
    ///
    /// Taking a snapshot takes a lock that the poller also takes. While the poller replaces a
    /// checkpoint that no snapshot leases, this call waits until the poller installs the state on
    /// the new checkpoint.
    ///
    /// ## Returns
    /// - `Result<Arc<DbReaderSnapshot>, Error>`: the snapshot of the reader's state
    ///
    /// ## Examples
    ///
    /// ```
    /// use {
    ///     bytes::Bytes,
    ///     slatedb::{
    ///         object_store::{memory::InMemory, ObjectStore},
    ///         Db, DbReader, Error,
    ///     },
    ///     std::sync::Arc,
    /// };
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     let db = Db::open("test_db", Arc::clone(&object_store)).await?;
    ///     db.put(b"key", b"old").await?;
    ///     db.flush().await?;
    ///
    ///     let reader = DbReader::builder("test_db", object_store).build().await?;
    ///     let snapshot = reader.snapshot().await?;
    ///
    ///     db.put(b"key", b"new").await?;
    ///     db.flush().await?;
    ///     reader.refresh().await?;
    ///
    ///     // The snapshot still sees the old state, the reader sees the new one.
    ///     assert_eq!(snapshot.get(b"key").await?, Some(Bytes::from_static(b"old")));
    ///     assert_eq!(reader.get(b"key").await?, Some(Bytes::from_static(b"new")));
    ///     Ok(())
    /// }
    /// ```
    pub async fn snapshot(&self) -> Result<Arc<DbReaderSnapshot>, crate::Error> {
        let snapshot = self.inner.snapshot().await?;
        Ok(Arc::new(snapshot))
    }

    /// Poll the database now, as the poller does at each
    /// [`DbReaderOptions::manifest_poll_interval`], and wait until the poll ends.
    ///
    /// The poll reads the latest manifest and the new WAL objects, and installs the newer state,
    /// if any. In [`DbReaderMode::ManagedCheckpoint`], it also maintains the reader's checkpoints,
    /// as each poll does. The periodic polls go on as before. Between two polls, the reader keeps
    /// serving the state it holds.
    ///
    /// ## Returns
    /// - `Ok(true)`: the reader holds a newer state (a newer manifest or newer WAL data) than
    ///   when the call began, installed by this poll or by a periodic poll meanwhile
    /// - `Ok(false)`: nothing changed, or the reader is pinned to a checkpoint
    ///   ([`DbReaderMode::Checkpoint`]), which never polls
    ///
    /// ## Errors
    /// - `Error`: if the poll failed. In [`DbReaderMode::ManagedCheckpoint`], a failed poll closes
    ///   the reader, as a failed periodic poll does. In [`DbReaderMode::FollowLatest`], the
    ///   reader keeps its last good state.
    pub async fn refresh(&self) -> Result<bool, crate::Error> {
        self.inner.check_closed()?;
        let Some(poller) = &self.poller else {
            return Ok(false);
        };
        let since = self.inner.state.read().version();
        let (reply, result) = oneshot::channel();
        if poller
            .try_send(DbReaderMessage::Refresh { since, reply })
            .is_err()
        {
            // The poller has stopped.
            self.inner.check_closed()?;
            return Err(SlateDBError::Closed.into());
        }
        match result.await {
            Ok(result) => result.map_err(Into::into),
            // The poller stopped before it answered.
            Err(_) => {
                self.inner.check_closed()?;
                Err(SlateDBError::Closed.into())
            }
        }
    }

    /// The lowest sequence number that a live [`DbReaderSnapshot`] of this reader reads at, or
    /// `None` if no snapshot is live. Takes no lock.
    ///
    /// A snapshot taken later reads at the sequence number of the reader state current at that
    /// time. The reader installs a new state and advances its durable sequence number together,
    /// under the state's write lock, so a new snapshot never reads below a durable sequence
    /// number that [`DbReader::last_committed_seq`] has already reported.
    pub fn min_snapshot_seq(&self) -> Option<u64> {
        self.inner.snapshots.min_seq()
    }

    /// Get a value from the database with default read options.
    ///
    /// The `Bytes` object returned contains a slice of an entire
    /// 4 KiB block. The block will be held in memory as long as the
    /// caller holds a reference to the `Bytes` object. Consider
    /// copying the data if you need to hold it for a long time.
    ///
    /// ## Arguments
    /// - `key`: the key to get
    ///
    /// ## Returns
    /// - `Result<Option<Bytes>, Error>`:
    ///     - `Some(Bytes)`: the value if it exists
    ///     - `None`: if the value does not exist
    ///
    /// ## Errors
    /// - `Error`: if there was an error getting the value
    ///
    /// ## Examples
    ///
    /// ```
    /// use {
    ///     slatedb::{
    ///         config::DbReaderOptions,
    ///         object_store::{memory::InMemory, ObjectStore},
    ///         Db, DbReader, DbReaderMode, Error,
    ///     },
    ///     std::sync::Arc,
    /// };
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     let db = Db::open("test_db", Arc::clone(&object_store)).await?;
    ///     db.put(b"key", b"value").await?;
    ///     db.flush().await?;
    ///
    ///     let reader = DbReader::open(
    ///         "test_db",
    ///         Arc::clone(&object_store),
    ///         DbReaderMode::ManagedCheckpoint,
    ///         DbReaderOptions::default(),
    ///     )
    ///     .await?;
    ///     assert_eq!(reader.get(b"key").await?, Some("value".into()));
    ///     Ok(())
    /// }
    /// ```
    pub async fn get<K: AsRef<[u8]> + Send>(&self, key: K) -> Result<Option<Bytes>, crate::Error> {
        self.get_with_options(key, &ReadOptions::default()).await
    }

    /// Get a value from the database with custom read options.
    ///
    /// The `Bytes` object returned contains a slice of an entire
    /// 4 KiB block. The block will be held in memory as long as the
    /// caller holds a reference to the `Bytes` object. Consider
    /// copying the data if you need to hold it for a long time.
    ///
    /// ## Arguments
    /// - `key`: the key to get
    /// - `options`: the read options to use (Note that [`ReadOptions::read_level`] has no effect
    ///   for readers, which can only observe committed state).
    ///
    /// ## Returns
    /// - `Result<Option<Bytes>, Error>`:
    ///     - `Some(Bytes)`: the value if it exists
    ///     - `None`: if the value does not exist
    ///
    /// ## Errors
    /// - `Error`: if there was an error getting the value
    ///
    /// ## Examples
    ///
    /// ```
    /// use {
    ///     slatedb::{
    ///         config::{DbReaderOptions, ReadOptions},
    ///         object_store::{memory::InMemory, ObjectStore},
    ///         Db, DbReader, DbReaderMode, Error,
    ///     },
    ///     std::sync::Arc,
    /// };
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     let db = Db::open("test_db", Arc::clone(&object_store)).await?;
    ///     db.put(b"key", b"value").await?;
    ///     db.flush().await?;
    ///
    ///     let reader = DbReader::open(
    ///         "test_db",
    ///         Arc::clone(&object_store),
    ///         DbReaderMode::ManagedCheckpoint,
    ///         DbReaderOptions::default(),
    ///     )
    ///     .await?;
    ///     assert_eq!(
    ///         db.get_with_options(b"key", &ReadOptions::default()).await?,
    ///         Some("value".into())
    ///     );
    ///     Ok(())
    /// }
    /// ```
    pub async fn get_with_options<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<Bytes>, crate::Error> {
        self.inner
            .get_with_options(key, options)
            .await
            .map_err(Into::into)
    }

    /// Get a key-value pair from the reader with default read options.
    pub async fn get_key_value<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
    ) -> Result<Option<KeyValue>, crate::Error> {
        self.get_key_value_with_options(key, &ReadOptions::default())
            .await
    }

    /// Get a key-value pair from the reader with custom read options.
    pub async fn get_key_value_with_options<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<KeyValue>, crate::Error> {
        let kv = self
            .inner
            .get_key_value_with_options(key, options)
            .await
            .map_err(crate::Error::from)?;
        Ok(kv)
    }

    /// Scan a range of keys using the default scan options.
    ///
    /// returns a `DbIterator`
    ///
    /// ## Arguments
    /// - `range`: the range of keys to scan
    ///
    /// ## Errors
    /// - `Error`: if there was an error scanning the range of keys
    ///
    /// ## Returns
    /// - `Result<DbIterator, Error>`: An iterator with the results of the scan
    ///
    /// ## Examples
    ///
    /// ```
    /// use {
    ///     slatedb::{
    ///         config::DbReaderOptions,
    ///         object_store::{memory::InMemory, ObjectStore},
    ///         Db, DbReader, DbReaderMode, Error,
    ///     },
    ///     std::sync::Arc,
    /// };
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     let db = Db::open("test_db", Arc::clone(&object_store)).await?;
    ///     db.put(b"a", b"a_value").await?;
    ///     db.put(b"b", b"b_value").await?;
    ///     db.flush().await?;
    ///
    ///     let reader = DbReader::open(
    ///         "test_db",
    ///         Arc::clone(&object_store),
    ///         DbReaderMode::ManagedCheckpoint,
    ///         DbReaderOptions::default(),
    ///     )
    ///     .await?;
    ///     let mut iter = reader.scan("a".."b").await?;
    ///     let kv = iter.next().await?.unwrap();
    ///     assert_eq!(kv.key.as_ref(), b"a");
    ///     assert_eq!(kv.value.as_ref(), b"a_value");
    ///     assert_eq!(None, iter.next().await?);
    ///     Ok(())
    /// }
    /// ```
    pub async fn scan<T>(&self, range: T) -> Result<DbIterator, crate::Error>
    where
        T: ByteRangeBounds + Send,
    {
        self.scan_with_options(range, &ScanOptions::default()).await
    }

    /// Scan a range of keys with the provided options.
    ///
    /// returns a `DbIterator`
    ///
    /// ## Arguments
    /// - `range`: the range of keys to scan
    /// - `options`: the read options to use (Note that [`ReadOptions::read_level`] has no effect
    ///   for readers, which can only observe committed state).
    ///
    /// ## Errors
    /// - `Error`: if there was an error scanning the range of keys
    ///
    /// ## Returns
    /// - `Result<DbIterator, Error>`: An iterator with the results of the scan
    ///
    /// ## Examples
    ///
    /// ```
    /// use slatedb::{Db, DbReader, DbReaderMode, config::DbReaderOptions, config::ScanOptions, config::DurabilityLevel, Error};
    /// use slatedb::object_store::{ObjectStore, memory::InMemory};
    /// use std::sync::Arc;
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     let db = Db::open("test_db", Arc::clone(&object_store)).await?;
    ///     db.put(b"a", b"a_value").await?;
    ///     db.put(b"b", b"b_value").await?;
    ///     db.flush().await?;
    ///
    ///     let reader = DbReader::open(
    ///       "test_db",
    ///       Arc::clone(&object_store),
    ///       DbReaderMode::ManagedCheckpoint,
    ///       DbReaderOptions::default(),
    ///     ).await?;
    ///     let mut iter = reader.scan_with_options("a".."b", &ScanOptions {
    ///         read_ahead_bytes: 1024 * 1024,
    ///         ..ScanOptions::default()
    ///     }).await?;
    ///     let kv = iter.next().await?.unwrap();
    ///     assert_eq!(kv.key.as_ref(), b"a");
    ///     assert_eq!(kv.value.as_ref(), b"a_value");
    ///     assert_eq!(None, iter.next().await?);
    ///     Ok(())
    /// }
    pub async fn scan_with_options<T>(
        &self,
        range: T,
        options: &ScanOptions,
    ) -> Result<DbIterator, crate::Error>
    where
        T: ByteRangeBounds + Send,
    {
        let start = range.start_bound().map(Bytes::copy_from_slice);
        let end = range.end_bound().map(Bytes::copy_from_slice);
        let range = BytesRange::from((start, end));
        self.inner
            .scan_with_options(range, options, None)
            .await
            .map_err(Into::into)
    }

    /// Scan keys that share the provided prefix, restricted to `subrange`,
    /// using the default scan options.
    ///
    /// The subrange bounds are key *suffixes* interpreted relative to the
    /// prefix: a bound `s` selects the full key `prefix ++ s`. Pass `..` to
    /// scan the prefix's entire keyspace.
    ///
    /// ## Arguments
    /// - `prefix`: the key prefix to scan
    /// - `subrange`: the range of key suffixes (relative to `prefix`) to scan; `..` scans all keys
    ///   with the prefix
    ///
    /// ## Returns
    /// - `Result<DbIterator, Error>`: An iterator with the results of the scan
    pub async fn scan_prefix<P, T>(
        &self,
        prefix: P,
        subrange: T,
    ) -> Result<DbIterator, crate::Error>
    where
        P: AsRef<[u8]> + Send,
        T: ByteRangeBounds + Send,
    {
        self.scan_prefix_with_options(prefix, subrange, &ScanOptions::default())
            .await
    }

    /// Scan keys that share the provided prefix, restricted to `subrange`,
    /// with custom options. See [`Self::scan_prefix`] for the subrange
    /// semantics.
    ///
    /// ## Arguments
    /// - `prefix`: the key prefix to scan
    /// - `subrange`: the range of key suffixes (relative to `prefix`) to scan; `..` scans all keys
    ///   with the prefix
    /// - `options`: the scan options to use
    ///
    /// ## Returns
    /// - `Result<DbIterator, Error>`: An iterator with the results of the scan
    pub async fn scan_prefix_with_options<P, T>(
        &self,
        prefix: P,
        subrange: T,
        options: &ScanOptions,
    ) -> Result<DbIterator, crate::Error>
    where
        P: AsRef<[u8]> + Send,
        T: ByteRangeBounds + Send,
    {
        let prefix = Bytes::copy_from_slice(prefix.as_ref());
        let range = BytesRange::from_prefix_and_subrange(prefix.as_ref(), subrange);
        self.inner
            .scan_with_options(range, options, Some(prefix))
            .await
            .map_err(Into::into)
    }

    /// Close the database reader.
    ///
    /// ## Returns
    /// - `Result<(), Error>`: if there was an error closing the reader
    ///
    /// ## Examples
    ///
    /// ```
    /// use {
    ///     slatedb::{
    ///         config::DbReaderOptions,
    ///         object_store::{memory::InMemory, ObjectStore},
    ///         Db, DbReader, DbReaderMode, Error,
    ///     },
    ///     std::sync::Arc,
    /// };
    ///
    /// #[tokio::main]
    /// async fn main() -> Result<(), Error> {
    ///     let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    ///     let db = Db::open("test_db", object_store.clone()).await?;
    ///     let options = DbReaderOptions::default();
    ///     let reader = DbReader::open(
    ///         "test_db",
    ///         object_store.clone(),
    ///         DbReaderMode::ManagedCheckpoint,
    ///         options,
    ///     )
    ///     .await?;
    ///     reader.close().await?;
    ///     Ok(())
    /// }
    /// ```
    pub async fn close(&self) -> Result<(), crate::Error> {
        self.task_executor
            .shutdown_task(DB_READER_TASK_NAME)
            .await
            .map_err(Into::<crate::Error>::into)?;

        self.checkpoint_observer.lock().take();

        if let Err(e) = self.inner.table_store.close_cache().await {
            warn!("failed to close block cache [error={:?}]", e);
        }

        Ok(())
    }
}

#[async_trait::async_trait]
impl DbReadOps for DbReader {
    async fn get_with_options<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<Bytes>, crate::Error> {
        DbReader::get_with_options(self, key, options).await
    }

    async fn get_key_value_with_options<K: AsRef<[u8]> + Send>(
        &self,
        key: K,
        options: &ReadOptions,
    ) -> Result<Option<KeyValue>, crate::Error> {
        DbReader::get_key_value_with_options(self, key, options).await
    }

    async fn scan_with_options<T>(
        &self,
        range: T,
        options: &ScanOptions,
    ) -> Result<DbIterator, crate::Error>
    where
        T: ByteRangeBounds + Send,
    {
        DbReader::scan_with_options(self, range, options).await
    }

    async fn scan_prefix_with_options<P, T>(
        &self,
        prefix: P,
        subrange: T,
        options: &ScanOptions,
    ) -> Result<DbIterator, crate::Error>
    where
        P: AsRef<[u8]> + Send,
        T: ByteRangeBounds + Send,
    {
        DbReader::scan_prefix_with_options(self, prefix, subrange, options).await
    }
}

impl DbMetadataOps for DbReader {
    fn manifest(&self) -> VersionedManifest {
        let state = Arc::clone(&self.inner.state.read());
        VersionedManifest::from(state.as_ref())
    }

    fn subscribe(&self) -> tokio::sync::watch::Receiver<DbStatus> {
        self.inner.status_manager.subscribe()
    }

    fn status(&self) -> DbStatus {
        self.inner.status()
    }
}

impl DbReader {
    /// See [`DbMetadataOps::manifest`].
    pub fn manifest(&self) -> VersionedManifest {
        <Self as DbMetadataOps>::manifest(self)
    }

    /// See [`DbMetadataOps::subscribe`].
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<DbStatus> {
        <Self as DbMetadataOps>::subscribe(self)
    }

    /// See [`DbMetadataOps::status`].
    pub fn status(&self) -> DbStatus {
        <Self as DbMetadataOps>::status(self)
    }

    /// Returns the durable sequence number of the current reader state without locking.
    #[inline]
    pub fn last_committed_seq(&self) -> u64 {
        self.inner.oracle.last_committed_seq()
    }

    /// Reads the zero-copy block index of `handle` through this reader's table store and block
    /// cache.
    pub async fn read_sst_index(&self, handle: &SsTableHandle) -> Result<SstIndex, crate::Error> {
        self.inner.check_closed()?;
        let index = self
            .inner
            .table_store
            .read_index(handle, true, Some(Bytes::new()), &ReadTrace::none(), None)
            .await?;
        Ok(SstIndex::from_owned(index))
    }
}

#[async_trait]
impl DbCacheManagerOps for DbReader {
    async fn warm_sst(
        &self,
        sst_id: SsTableId,
        targets: &[CacheTarget],
    ) -> Result<(), crate::Error> {
        self.inner.check_closed()?;
        let manifest = self.manifest();
        db_cache_manager::warm_sst_impl(&self.inner.table_store, manifest.core(), sst_id, targets)
            .await
    }

    async fn evict_cached_sst(
        &self,
        sst: &SsTableHandle,
        targets: &[CacheTarget],
    ) -> Result<(), crate::Error> {
        self.inner.check_closed()?;
        let manifest = self.manifest();
        db_cache_manager::evict_cached_sst_impl(
            &self.inner.table_store,
            manifest.core(),
            sst,
            targets,
        )
        .await
    }

    async fn flush_cache_to_disk(&self) -> Result<(), crate::Error> {
        self.inner.check_closed()?;
        db_cache_manager::flush_cache_to_disk_impl(&self.inner.table_store).await
    }
}

#[cfg(test)]
mod tests {
    use crate::wal::slatedb::reader::SlateDbWalReaderOptions;
    use {
        super::{DbReaderMessage, ManifestPoller, ReaderState, WalReplayEnd},
        crate::db_reader_snapshot::SnapshotRegistry,
        crate::{
            block_cache_policy::BlockCachePolicy,
            clock::MonotonicClock,
            config::{
                CheckpointOptions, CheckpointScope, CloseOptions, FlushOptions, FlushType,
                MergeOptions, PutOptions, Settings, WriteOptions,
            },
            db_reader::{DbReader, DbReaderInner, DbReaderMode, DbReaderOptions},
            db_state::SstType,
            db_stats::DbStats,
            db_status::DbStatusManager,
            dispatcher::MessageHandler,
            error::SlateDBError,
            format::sst::SsTableFormat,
            iter::IterationOrder,
            manifest::{
                store::{ManifestStore, StoredManifest},
                Manifest, ManifestCore, VersionedManifest,
            },
            mem_table::{ImmutableMemtable, WritableKVTable},
            merge_operator::MergeOperatorType,
            oracle::DbReaderOracle,
            paths::PathResolver,
            proptest_util::{rng::new_test_rng, sample},
            reader::Reader,
            tablestore::{TableStore, TableStoreKind},
            test_utils,
            types::RowEntry,
            wal::{
                slatedb::store::WalTableStore, WalError, WalFileRange, WalIterator,
                WalReader as WalReaderTrait, WalRows,
            },
            CloseReason, Db,
        },
        bytes::Bytes,
        fail_parallel::FailPointRegistry,
        object_store::{memory::InMemory, path::Path, ObjectStore, ObjectStoreExt},
        rstest::rstest,
        slatedb_common::{
            clock::{DefaultSystemClock, SystemClock},
            DbRand, MockSystemClock,
        },
        std::{
            collections::{BTreeMap, BTreeSet, VecDeque},
            sync::{
                atomic::{AtomicUsize, Ordering},
                Arc,
            },
            time::Duration,
        },
        uuid::Uuid,
    };

    struct EmptyTestWalIterator;

    #[async_trait::async_trait]
    impl WalIterator for EmptyTestWalIterator {
        async fn next(&mut self) -> Result<Option<WalRows>, WalError> {
            Ok(None)
        }
    }

    #[derive(Default)]
    struct CountingWalReader {
        iterator_calls: AtomicUsize,
        last_wal_file_id_calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl WalReaderTrait for CountingWalReader {
        async fn iterator(
            &self,
            _wal_file_id_range: WalFileRange,
        ) -> Result<Box<dyn WalIterator>, WalError> {
            self.iterator_calls.fetch_add(1, Ordering::Relaxed);
            Ok(Box::new(EmptyTestWalIterator))
        }

        async fn last_wal_file_id(&self, _replay_after_wal_id: u64) -> Result<u64, WalError> {
            self.last_wal_file_id_calls.fetch_add(1, Ordering::Relaxed);
            Ok(10)
        }
    }

    #[tokio::test]
    async fn should_get_value_from_db() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let key = b"test_key";
        let value = b"test_value";

        db.put(key, value)
            .await
            .unwrap()
            .await_durable()
            .await
            .unwrap();
        db.flush().await.unwrap();

        let reader = DbReader::open(
            path.clone(),
            Arc::clone(&object_store),
            DbReaderMode::ManagedCheckpoint,
            DbReaderOptions::default(),
        )
        .await
        .unwrap();

        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(value))
        );
    }

    #[tokio::test]
    async fn db_reader_builder_should_use_custom_wal_reader() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_custom_wal_reader");
        let db = Db::open(path.clone(), Arc::clone(&object_store))
            .await
            .unwrap();
        db.close().await.unwrap();

        let wal_reader = Arc::new(CountingWalReader::default());
        let reader = DbReader::builder(path, object_store)
            .with_reader_mode(DbReaderMode::FollowLatest)
            .with_wal_reader(wal_reader.clone())
            .with_options(DbReaderOptions {
                manifest_poll_interval: Duration::from_secs(60 * 60),
                ..DbReaderOptions::default()
            })
            .build()
            .await
            .unwrap();

        assert!(wal_reader.last_wal_file_id_calls.load(Ordering::Relaxed) > 0);
        assert!(wal_reader.iterator_calls.load(Ordering::Relaxed) > 0);
        reader.close().await.unwrap();
    }

    #[tokio::test]
    async fn should_return_current_versioned_manifest() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_reader_manifest_accessor");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        db.put(b"test_key", b"test_value").await.unwrap();
        db.flush().await.unwrap();

        let reader = DbReader::open(
            path,
            object_store,
            DbReaderMode::ManagedCheckpoint,
            DbReaderOptions::default(),
        )
        .await
        .unwrap();

        let manifest = reader.manifest();
        let expected: VersionedManifest =
            VersionedManifest::from(reader.inner.state.read().as_ref());
        assert_eq!(manifest, expected);
    }

    #[tokio::test]
    async fn should_get_latest_value_from_checkpoint() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let key = b"test_key";
        let value1 = b"test_value";
        let value2 = b"updated_value";

        db.put(key, value1).await.unwrap();
        db.flush().await.unwrap();
        db.put(key, value2).await.unwrap();
        let checkpoint_result = db
            .create_checkpoint(CheckpointScope::All, &CheckpointOptions::default())
            .await
            .unwrap();

        let reader = DbReader::open_internal(
            test_provider.manifest_store(),
            test_provider.table_store(),
            test_provider.wal_store(),
            DbReaderMode::Checkpoint(checkpoint_result.id),
            None,
            None,
            None,
            DbReaderOptions::default(),
            test_provider.system_clock.clone(),
            test_provider.rand.clone(),
            slatedb_common::metrics::MetricsRecorderHelper::noop(),
            None,
        )
        .await
        .unwrap();

        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(value2))
        );
    }

    #[tokio::test]
    async fn should_get_from_checkpoint() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let key = b"test_key";
        let checkpoint_value = b"test_value";
        let updated_value = b"updated_value";

        db.put(key, checkpoint_value).await.unwrap();
        let checkpoint_result = db
            .create_checkpoint(CheckpointScope::All, &CheckpointOptions::default())
            .await
            .unwrap();
        db.put(key, updated_value).await.unwrap();

        let reader = DbReader::open(
            path.clone(),
            Arc::clone(&object_store),
            DbReaderMode::Checkpoint(checkpoint_result.id),
            DbReaderOptions::default(),
        )
        .await
        .unwrap();

        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(checkpoint_value))
        );
    }

    #[tokio::test]
    async fn should_report_memtable_segments_in_status() {
        // given
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = "/tmp/test_reader_subscribe_reports_memtable_segments";
        let db = Db::builder(path, object_store.clone())
            .with_settings(Settings::default())
            .with_segment_extractor(Arc::new(test_utils::FixedThreeBytePrefixExtractor))
            .build()
            .await
            .unwrap();
        let write_opts = WriteOptions {
            ..Default::default()
        };
        db.put_with_options(b"abc-1", b"v1", &PutOptions::default(), &write_opts)
            .await
            .unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::Wal,
        })
        .await
        .unwrap();

        // when
        let reader = DbReader::builder(path, object_store.clone())
            .with_segment_extractor(Arc::new(test_utils::FixedThreeBytePrefixExtractor))
            .build()
            .await
            .unwrap();

        // then
        let prefixes: Vec<Bytes> = reader
            .status()
            .list_segments()
            .into_iter()
            .map(|seg| seg.prefix)
            .collect();
        assert_eq!(prefixes, vec![Bytes::from_static(b"abc")]);
    }

    #[tokio::test]
    async fn should_reject_reader_with_mismatched_extractor() {
        #[derive(Debug)]
        struct OtherExtractor;
        impl crate::prefix_extractor::PrefixExtractor for OtherExtractor {
            fn name(&self) -> &str {
                "other"
            }
            fn prefix_len(&self, _target: &crate::prefix_extractor::PrefixTarget) -> Option<usize> {
                Some(3)
            }
        }

        // given
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = "/tmp/test_reader_rejects_mismatched_extractor";
        let db = Db::builder(path, object_store.clone())
            .with_settings(Settings::default())
            .with_segment_extractor(Arc::new(test_utils::FixedThreeBytePrefixExtractor))
            .build()
            .await
            .unwrap();
        db.close().await.unwrap();

        // when
        let err = match DbReader::builder(path, object_store.clone())
            .with_segment_extractor(Arc::new(OtherExtractor))
            .build()
            .await
        {
            Ok(_) => panic!("expected mismatched-extractor error"),
            Err(err) => err,
        };

        // then
        assert_eq!(err.kind(), crate::ErrorKind::Invalid);

        // when
        // a segmented database also rejects a reader opened without any extractor
        let err = match DbReader::builder(path, object_store).build().await {
            Ok(_) => panic!("expected missing-extractor error"),
            Err(err) => err,
        };

        // then
        assert_eq!(err.kind(), crate::ErrorKind::Invalid);
        assert!(
            err.to_string()
                .contains("segment extractor configuration mismatch"),
            "unexpected error message: {err}"
        );
    }

    #[tokio::test]
    async fn should_list_checkpoint_segments_for_checkpoint_reader() {
        // given
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = "/tmp/test_reader_lists_checkpoint_segments";
        let db = Db::builder(path, object_store.clone())
            .with_settings(Settings::default())
            .with_segment_extractor(Arc::new(test_utils::FixedThreeBytePrefixExtractor))
            .build()
            .await
            .unwrap();
        let write_opts = WriteOptions {
            ..Default::default()
        };
        db.put_with_options(b"abc-1", b"v1", &PutOptions::default(), &write_opts)
            .await
            .unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();
        let checkpoint = db
            .create_checkpoint(CheckpointScope::All, &CheckpointOptions::default())
            .await
            .unwrap();
        db.put_with_options(b"xyz-1", b"v2", &PutOptions::default(), &write_opts)
            .await
            .unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();
        db.close().await.unwrap();

        // when
        let reader = DbReader::builder(path, object_store)
            .with_segment_extractor(Arc::new(test_utils::FixedThreeBytePrefixExtractor))
            .with_reader_mode(DbReaderMode::Checkpoint(checkpoint.id))
            .build()
            .await
            .unwrap();

        // then
        let segments: Vec<Bytes> = reader
            .status()
            .list_segments()
            .into_iter()
            .map(|seg| seg.prefix)
            .collect();
        assert_eq!(segments, vec![Bytes::from_static(b"abc")]);
    }

    #[tokio::test]
    async fn should_fail_if_db_is_uninitialized() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let manifest_store = test_provider.manifest_store();

        let parent_manifest = Manifest::initial(ManifestCore::new());
        let parent_path = "/tmp/parent_store".to_string();
        let source_checkpoint_id = Uuid::new_v4();

        let _ = StoredManifest::store_uninitialized_clone(
            Arc::clone(&manifest_store),
            Manifest::cloned(
                &parent_manifest,
                parent_path,
                source_checkpoint_id,
                Arc::new(DbRand::default()),
            ),
            Arc::new(DefaultSystemClock::new()),
        )
        .await
        .unwrap();

        let err = test_provider
            .new_db_reader(DbReaderOptions::default(), None, None)
            .await;
        assert!(matches!(err, Err(SlateDBError::InvalidDBState)));
    }

    #[tokio::test]
    async fn should_scan_from_checkpoint() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let checkpoint_key = b"checkpoint_key";
        let value = b"value";

        db.put(checkpoint_key, value).await.unwrap();
        let checkpoint_result = db
            .create_checkpoint(CheckpointScope::All, &CheckpointOptions::default())
            .await
            .unwrap();

        let post_checkpoint_key = b"post_checkpoint_key";
        db.put(post_checkpoint_key, value).await.unwrap();

        let reader = test_provider
            .new_db_reader(DbReaderOptions::default(), Some(checkpoint_result.id), None)
            .await
            .unwrap();

        let mut db_iter = reader.scan(..).await.unwrap();
        let mut table = BTreeMap::new();
        table.insert(
            Bytes::copy_from_slice(checkpoint_key),
            Bytes::copy_from_slice(value),
        );

        test_utils::assert_ranged_db_scan(&table, .., IterationOrder::Ascending, &mut db_iter)
            .await;
    }

    #[tokio::test(start_paused = true)]
    async fn follow_latest_should_refresh_without_object_store_writes() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_follow_latest_reader");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));
        let db = test_provider.new_db(Settings::default()).await.unwrap();

        let key = b"key";
        db.put(key, b"initial").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        let recording_store = Arc::new(test_utils::RecordingObjectStore::new(Arc::clone(
            &object_store,
        )));
        let reader_store: Arc<dyn ObjectStore> = recording_store.clone();
        let reader = DbReader::open(
            path,
            reader_store,
            DbReaderMode::FollowLatest,
            DbReaderOptions {
                manifest_poll_interval: Duration::from_millis(100),
                // FollowLatest does not create a checkpoint, so checkpoint validation is
                // intentionally inapplicable to this mode.
                checkpoint_lifetime: Duration::ZERO,
                ..DbReaderOptions::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(b"initial"))
        );
        let initial_manifest = reader.manifest();
        let initial_manifest_id = initial_manifest.id();

        db.put(key, b"updated").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();
        let latest_manifest = test_provider
            .manifest_store()
            .read_latest_manifest()
            .await
            .unwrap();
        assert!(latest_manifest.id > initial_manifest_id);
        assert!(latest_manifest.manifest.core.checkpoints.is_empty());

        let mut poller = ManifestPoller {
            inner: Arc::clone(&reader.inner),
            write_observer: None,
        };
        poller.handle(DbReaderMessage::PollManifest).await.unwrap();

        assert!(reader.manifest().id() >= latest_manifest.id);
        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(b"updated"))
        );

        let refreshed_manifest_id = reader.manifest().id();
        reader
            .inner
            .apply_latest_manifest(initial_manifest, None)
            .await
            .unwrap();
        assert_eq!(reader.manifest().id(), refreshed_manifest_id);
        assert!(recording_store.write_kinds().is_empty());

        reader.close().await.unwrap();
        assert!(recording_store.write_kinds().is_empty());
    }

    #[tokio::test]
    async fn follow_latest_refresh_failure_should_keep_last_good_state() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_follow_latest_refresh_failure");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let db = test_provider.new_db(Settings::default()).await.unwrap();

        db.put(b"key", b"value").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();
        db.close().await.unwrap();

        let reader = DbReader::open_internal(
            test_provider.manifest_store(),
            test_provider.table_store(),
            test_provider.wal_store(),
            DbReaderMode::FollowLatest,
            None,
            None,
            None,
            DbReaderOptions {
                manifest_poll_interval: Duration::from_secs(60 * 60),
                ..DbReaderOptions::default()
            },
            test_provider.system_clock.clone(),
            test_provider.rand.clone(),
            slatedb_common::metrics::MetricsRecorderHelper::noop(),
            None,
        )
        .await
        .unwrap();
        let manifest_id = reader.manifest().id();

        let manifest_store = test_provider.manifest_store();
        let mut saved_manifests = Vec::new();
        for manifest in manifest_store.list_manifests(..).await.unwrap() {
            let location = manifest.metadata.location;
            let bytes = object_store
                .get(&location)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            object_store.delete(&location).await.unwrap();
            saved_manifests.push((location, bytes));
        }

        let mut poller = ManifestPoller {
            inner: Arc::clone(&reader.inner),
            write_observer: None,
        };
        poller.handle(DbReaderMessage::PollManifest).await.unwrap();

        assert_eq!(reader.manifest().id(), manifest_id);
        assert_eq!(
            reader.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"value"))
        );

        for (location, bytes) in saved_manifests {
            object_store.put(&location, bytes.into()).await.unwrap();
        }
        let db = test_provider.new_db(Settings::default()).await.unwrap();
        db.put(b"key", b"updated").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();
        db.close().await.unwrap();

        poller.handle(DbReaderMessage::PollManifest).await.unwrap();
        assert!(reader.manifest().id() > manifest_id);
        assert_eq!(
            reader.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"updated"))
        );
        reader.close().await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn should_reestablish_reader_checkpoint() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db_options = Settings {
            l0_sst_size_bytes: 256,
            ..Settings::default()
        };
        let db = test_provider.new_db(db_options).await.unwrap();
        let reader_options = DbReaderOptions {
            manifest_poll_interval: Duration::from_millis(10),
            ..DbReaderOptions::default()
        };
        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();
        let manifest_store = test_provider.manifest_store();
        let manifest = manifest_store.read_latest_manifest().await.unwrap();
        let initial_checkpoint_id = manifest.manifest.core.checkpoints.first().unwrap().id;

        let mut rng = new_test_rng(None);
        let table = sample::table(&mut rng, 256, 10);
        for (key, value) in &table {
            db.put(key, value).await.unwrap();
        }
        db.flush().await.unwrap();

        tokio::time::sleep(Duration::from_millis(20)).await;
        let mut db_iter = reader.scan(..).await.unwrap();
        test_utils::assert_ranged_db_scan(&table, .., IterationOrder::Ascending, &mut db_iter)
            .await;

        let manifest = manifest_store.read_latest_manifest().await.unwrap();
        assert!(!manifest.manifest.core.checkpoints.is_empty());
        assert_eq!(
            None,
            manifest
                .manifest
                .core
                .find_checkpoint(initial_checkpoint_id)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn should_refresh_reader_checkpoint() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let _db = test_provider.new_db(Settings::default()).await;
        let reader_options = DbReaderOptions {
            manifest_poll_interval: Duration::from_millis(500),
            checkpoint_lifetime: Duration::from_millis(1000),
            ..DbReaderOptions::default()
        };

        let manifest_store = test_provider.manifest_store();
        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();

        let initial_manifest = manifest_store.read_latest_manifest().await.unwrap();
        assert_eq!(1, initial_manifest.manifest.core.checkpoints.len());
        let initial_reader_checkpoint = initial_manifest
            .manifest
            .core
            .checkpoints
            .first()
            .unwrap()
            .clone();

        tokio::time::sleep(Duration::from_millis(5000)).await;

        let updated_manifest = manifest_store.read_latest_manifest().await.unwrap();
        assert_eq!(1, updated_manifest.manifest.core.checkpoints.len());
        let updated_reader_checkpoint = updated_manifest
            .manifest
            .core
            .checkpoints
            .first()
            .unwrap()
            .clone();
        assert_eq!(initial_reader_checkpoint.id, updated_reader_checkpoint.id);
        assert!(
            updated_reader_checkpoint.expire_time.unwrap()
                > initial_reader_checkpoint.expire_time.unwrap()
        );

        // The checkpoint is removed on shutdown
        reader.close().await.unwrap();
        let updated_manifest = manifest_store.read_latest_manifest().await.unwrap();
        assert_eq!(0, updated_manifest.manifest.core.checkpoints.len());
    }

    // Regression test for https://github.com/slatedb/slatedb/issues/1750.
    // It constructs DbReaderInner without the background manifest poller,
    // advances a mock clock past the first checkpoint refresh deadline, then
    // verifies the next manual poll does not write another manifest before
    // half of the refreshed checkpoint lifetime has elapsed.
    #[tokio::test]
    async fn should_not_refresh_reader_checkpoint_on_every_poll() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_db_reader_checkpoint_refresh_cadence_{}",
            Uuid::new_v4()
        ));
        let clock = Arc::new(MockSystemClock::new());
        let mut test_provider = TestProvider::new(path, Arc::clone(&object_store));
        test_provider.system_clock = clock.clone();

        let manifest_store = test_provider.manifest_store();
        let table_store = test_provider.table_store();

        // Seed the DB with its initial manifest. Opening a reader without a
        // user-provided checkpoint will add a second manifest containing the
        // self-established reader checkpoint.
        let stored_manifest = StoredManifest::create_new_db(
            Arc::clone(&manifest_store),
            ManifestCore::new(),
            clock.clone(),
        )
        .await
        .unwrap();
        let recorder = slatedb_common::metrics::MetricsRecorderHelper::noop();

        // Build DbReaderInner directly instead of DbReader so no spawned poller
        // can race the manual calls to maybe_refresh_checkpoint below.
        let inner = DbReaderInner::new(
            Arc::clone(&manifest_store),
            table_store,
            test_provider.wal_store(),
            None,
            DbReaderOptions {
                manifest_poll_interval: Duration::from_millis(100),
                checkpoint_lifetime: Duration::from_millis(1000),
                ..DbReaderOptions::default()
            },
            DbReaderMode::ManagedCheckpoint,
            None,
            None,
            clock.clone(),
            test_provider.rand.clone(),
            recorder,
            stored_manifest,
        )
        .await
        .unwrap();

        // Manifest 1 is the initial DB manifest. Manifest 2 is written when
        // DbReaderInner creates its checkpoint.
        let initial_manifests = manifest_store.list_manifests(..).await.unwrap();
        assert_eq!(
            2,
            initial_manifests.len(),
            "expected initial db manifest plus reader checkpoint manifest"
        );

        // Move just past the first refresh deadline: the checkpoint was created
        // at t=0 with a 1000ms lifetime, so checkpoint_lifetime / 2 is 500ms.
        // This refresh is expected and should write exactly one new manifest.
        clock.advance(Duration::from_millis(501)).await;
        let mut stored_manifest = StoredManifest::load(Arc::clone(&manifest_store), clock.clone())
            .await
            .unwrap();
        inner
            .maybe_refresh_checkpoint(&mut stored_manifest, None)
            .await
            .unwrap();

        let manifests_after_first_refresh = manifest_store.list_manifests(..).await.unwrap();
        assert_eq!(3, manifests_after_first_refresh.len());

        // Simulate the next manifest poll 100ms later. Because the first
        // refresh extended the checkpoint lifetime to t=1501ms, the next
        // refresh deadline should be t=1001ms. A second manifest here shows
        // the in-memory checkpoint expiry was not updated after the refresh.
        clock.advance(Duration::from_millis(100)).await;
        let mut stored_manifest = StoredManifest::load(Arc::clone(&manifest_store), clock.clone())
            .await
            .unwrap();
        inner
            .maybe_refresh_checkpoint(&mut stored_manifest, None)
            .await
            .unwrap();

        // Correct behavior keeps the manifest count at 3.
        let manifests_after_second_poll = manifest_store.list_manifests(..).await.unwrap();
        assert_eq!(
            manifests_after_first_refresh.len(),
            manifests_after_second_poll.len(),
            "checkpoint refresh should not write another manifest until half of the refreshed lifetime has elapsed"
        );
    }

    // Regression test for https://github.com/slatedb/slatedb/issues/1888.
    // If a poll tick stalls past the refresh deadline (e.g. during an object
    // store brownout), the reader's checkpoint can expire and be reaped by the
    // writer's GC. The next refresh must re-establish a fresh checkpoint
    // instead of failing the reader permanently with CheckpointMissing.
    #[tokio::test]
    async fn should_reestablish_reader_checkpoint_when_missing() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_db_reader_reestablish_missing_checkpoint_{}",
            Uuid::new_v4()
        ));
        let clock = Arc::new(MockSystemClock::new());
        let mut test_provider = TestProvider::new(path, Arc::clone(&object_store));
        test_provider.system_clock = clock.clone();

        let manifest_store = test_provider.manifest_store();
        let table_store = test_provider.table_store();

        let stored_manifest = StoredManifest::create_new_db(
            Arc::clone(&manifest_store),
            ManifestCore::new(),
            clock.clone(),
        )
        .await
        .unwrap();
        let recorder = slatedb_common::metrics::MetricsRecorderHelper::noop();

        // Build DbReaderInner directly so no spawned poller can race the
        // manual call to maybe_refresh_checkpoint below.
        let inner = DbReaderInner::new(
            Arc::clone(&manifest_store),
            table_store,
            test_provider.wal_store(),
            None,
            DbReaderOptions {
                manifest_poll_interval: Duration::from_millis(100),
                checkpoint_lifetime: Duration::from_millis(1000),
                ..DbReaderOptions::default()
            },
            DbReaderMode::ManagedCheckpoint,
            None,
            None,
            clock.clone(),
            test_provider.rand.clone(),
            recorder,
            stored_manifest,
        )
        .await
        .unwrap();
        let reader_checkpoint_id = inner.state.read().checkpoint.as_ref().unwrap().id;

        // Simulate the writer's GC reaping the expired checkpoint.
        let mut stored_manifest = StoredManifest::load(Arc::clone(&manifest_store), clock.clone())
            .await
            .unwrap();
        stored_manifest
            .delete_checkpoint(reader_checkpoint_id)
            .await
            .unwrap();

        // Move past the refresh deadline (checkpoint_lifetime / 2) and poll.
        clock.advance(Duration::from_millis(501)).await;
        let mut stored_manifest = StoredManifest::load(Arc::clone(&manifest_store), clock.clone())
            .await
            .unwrap();
        inner
            .maybe_refresh_checkpoint(&mut stored_manifest, None)
            .await
            .unwrap();

        // The reader should have replaced the reaped checkpoint with a new one.
        let new_checkpoint_id = inner.state.read().checkpoint.as_ref().unwrap().id;
        assert_ne!(reader_checkpoint_id, new_checkpoint_id);
        let latest_manifest = manifest_store.read_latest_manifest().await.unwrap();
        let checkpoints = &latest_manifest.manifest.core.checkpoints;
        assert_eq!(1, checkpoints.len());
        assert_eq!(new_checkpoint_id, checkpoints[0].id);
    }

    #[tokio::test(start_paused = true)]
    async fn should_replay_new_wals() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));
        let db = test_provider.new_db(Settings::default()).await.unwrap();

        let reader_options = DbReaderOptions {
            manifest_poll_interval: Duration::from_millis(500),
            checkpoint_lifetime: Duration::from_millis(1000),
            ..DbReaderOptions::default()
        };

        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();
        let key = b"test_key";
        let value = b"test_value";
        db.put(key, value)
            .await
            .unwrap()
            .await_durable()
            .await
            .unwrap();
        db.flush().await.unwrap();

        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(value))
        );
    }

    #[tokio::test]
    async fn replay_wal_into_should_use_latest_existing_table_and_keep_newest_first_order() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_replay_order");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();

        write_wal_sst(
            Arc::clone(&wal_store),
            3,
            vec![RowEntry::new_value(b"stale_key", b"stale_value", 3)],
        )
        .await
        .unwrap();
        write_wal_sst(
            Arc::clone(&wal_store),
            4,
            vec![RowEntry::new_value(b"fresh_key", b"fresh_value", 4)],
        )
        .await
        .unwrap();

        let mut into_tables = VecDeque::new();
        into_tables.push_front(immutable_memtable(
            3,
            vec![RowEntry::new_value(b"stale_key", b"stale_value", 3)],
        ));
        into_tables.push_back(immutable_memtable(
            2,
            vec![RowEntry::new_value(b"older_key", b"older_value", 2)],
        ));

        let mut core = ManifestCore::new();
        core.next_wal_sst_id = 5;
        let status_manager = status_manager_for_core(&core);

        let (last_wal_id, last_committed_seq) = DbReaderInner::replay_wal_into(
            Arc::clone(&table_store),
            &native_wal_reader(&wal_store, &status_manager),
            &DbReaderOptions::default(),
            &core,
            &mut into_tables,
            WalReplayEnd::Manifest,
            None,
        )
        .await
        .unwrap();

        assert_eq!(last_wal_id, 4);
        assert_eq!(last_committed_seq, 4);

        let newest_replayed = into_tables.front().unwrap();
        assert_eq!(newest_replayed.recent_flushed_wal_id(), 4);

        let newest_table = newest_replayed.table();
        let mut newest_iter = newest_table.iter();
        test_utils::assert_iterator(
            &mut newest_iter,
            vec![RowEntry::new_value(b"fresh_key", b"fresh_value", 4)],
        )
        .await;
    }

    #[tokio::test]
    async fn replay_wal_into_should_treat_missing_wal_sst_as_end_of_iteration() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_missing_wal");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();

        write_wal_sst(
            Arc::clone(&wal_store),
            1,
            vec![RowEntry::new_value(b"key", b"value", 1)],
        )
        .await
        .unwrap();

        let mut into_tables = VecDeque::new();
        let mut core = ManifestCore::new();
        core.next_wal_sst_id = 3;
        let status_manager = status_manager_for_core(&core);

        let (last_wal_id, last_committed_seq) = DbReaderInner::replay_wal_into(
            Arc::clone(&table_store),
            &native_wal_reader(&wal_store, &status_manager),
            &DbReaderOptions::default(),
            &core,
            &mut into_tables,
            WalReplayEnd::Manifest,
            None,
        )
        .await
        .unwrap();

        // WAL 2 is missing and ends the iteration, but the rows already replayed
        // from WAL 1 must still be returned.
        assert_eq!(last_wal_id, 1);
        assert_eq!(last_committed_seq, 1);
        assert_eq!(into_tables.len(), 1);
        assert_eq!(into_tables.front().unwrap().recent_flushed_wal_id(), 1);
    }

    #[tokio::test]
    async fn replay_wal_into_should_keep_previously_replayed_tables_before_missing_wal_sst() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_missing_wal_after_replay");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();

        let wal_1_row = RowEntry::new_value(b"a", &[b'a'; 8], 1);
        let wal_2_row_1 = RowEntry::new_value(b"b", &[b'b'; 40], 2);
        let wal_2_row_2 = RowEntry::new_value(b"c", &[b'c'; 40], 3);

        let max_memtable_bytes = table_store.estimate_encoded_size_compacted(
            2,
            wal_1_row.estimated_size() + wal_2_row_1.estimated_size(),
        ) as u64;

        write_wal_sst(Arc::clone(&wal_store), 1, vec![wal_1_row.clone()])
            .await
            .unwrap();
        write_wal_sst(
            Arc::clone(&wal_store),
            2,
            vec![wal_2_row_1.clone(), wal_2_row_2.clone()],
        )
        .await
        .unwrap();

        let mut into_tables = VecDeque::new();
        let mut core = ManifestCore::new();
        // Force the reader to attempt to read up to 4 even though 3 and 4 don't exist.
        core.next_wal_sst_id = 4;
        let reader_options = DbReaderOptions {
            max_memtable_bytes,
            ..DbReaderOptions::default()
        };
        let status_manager = status_manager_for_core(&core);

        let (last_wal_id, last_committed_seq) = DbReaderInner::replay_wal_into(
            Arc::clone(&table_store),
            &native_wal_reader(&wal_store, &status_manager),
            &reader_options,
            &core,
            &mut into_tables,
            WalReplayEnd::Manifest,
            None,
        )
        .await
        .unwrap();

        assert_eq!(last_wal_id, 2);
        assert_eq!(last_committed_seq, 3);
        assert_eq!(into_tables.len(), 1);

        let replayed = into_tables.front().unwrap();
        assert_eq!(replayed.recent_flushed_wal_id(), 2);

        let mut replayed_iter = replayed.table().iter();
        test_utils::assert_iterator(
            &mut replayed_iter,
            vec![wal_1_row, wal_2_row_1, wal_2_row_2],
        )
        .await;
    }

    #[tokio::test]
    async fn replay_wal_into_should_noop_for_fresh_db_with_no_writes() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_fresh_db_no_writes");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();

        let mut into_tables = VecDeque::new();
        let core = ManifestCore::new();
        let status_manager = status_manager_for_core(&core);

        let (last_wal_id, last_committed_seq) = DbReaderInner::replay_wal_into(
            Arc::clone(&table_store),
            &native_wal_reader(&wal_store, &status_manager),
            &DbReaderOptions::default(),
            &core,
            &mut into_tables,
            WalReplayEnd::Latest,
            None,
        )
        .await
        .unwrap();

        assert_eq!(last_wal_id, 0);
        assert_eq!(last_committed_seq, 0);
        assert!(into_tables.is_empty());
    }

    #[tokio::test]
    async fn replay_wal_into_should_replay_single_wal_for_fresh_db() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_fresh_db_one_wal");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();

        let wal_row = RowEntry::new_value(b"key", b"value", 1);
        write_wal_sst(Arc::clone(&wal_store), 1, vec![wal_row.clone()])
            .await
            .unwrap();

        let mut into_tables = VecDeque::new();
        let core = ManifestCore::new();
        let status_manager = status_manager_for_core(&core);

        let (last_wal_id, last_committed_seq) = DbReaderInner::replay_wal_into(
            Arc::clone(&table_store),
            &native_wal_reader(&wal_store, &status_manager),
            &DbReaderOptions::default(),
            &core,
            &mut into_tables,
            WalReplayEnd::Latest,
            None,
        )
        .await
        .unwrap();

        assert_eq!(last_wal_id, 1);
        assert_eq!(last_committed_seq, 1);
        assert_eq!(into_tables.len(), 1);

        let replayed = into_tables.front().unwrap();
        assert_eq!(replayed.recent_flushed_wal_id(), 1);

        let mut replayed_iter = replayed.table().iter();
        test_utils::assert_iterator(&mut replayed_iter, vec![wal_row]).await;
    }

    #[tokio::test]
    async fn replay_wal_into_should_preserve_existing_last_committed_seq_for_empty_fence_wal() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_empty_fence_wal");
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();

        write_wal_sst(Arc::clone(&wal_store), 6, vec![])
            .await
            .unwrap();

        let mut into_tables = VecDeque::new();
        into_tables.push_front(immutable_memtable(
            5,
            vec![
                RowEntry::new_value(b"existing_key_1", b"existing_value_1", 9),
                RowEntry::new_value(b"existing_key_2", b"existing_value_2", 10),
            ],
        ));

        let mut core = ManifestCore::new();
        core.last_l0_seq = 8;
        core.next_wal_sst_id = 5;
        let status_manager = status_manager_for_core(&core);

        let (last_wal_id, last_committed_seq) = DbReaderInner::replay_wal_into(
            Arc::clone(&table_store),
            &native_wal_reader(&wal_store, &status_manager),
            &DbReaderOptions::default(),
            &core,
            &mut into_tables,
            WalReplayEnd::Latest,
            None,
        )
        .await
        .unwrap();

        assert_eq!(last_wal_id, 6);
        assert_eq!(last_committed_seq, 10);
    }

    #[tokio::test(start_paused = true)]
    async fn should_fail_new_reads_if_manifest_poller_crashes() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));
        let _db = test_provider.new_db(Settings::default()).await.unwrap();

        let reader_options = DbReaderOptions {
            manifest_poll_interval: Duration::from_millis(500),
            ..DbReaderOptions::default()
        };
        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();

        fail_parallel::cfg(
            Arc::clone(&test_provider.fp_registry),
            "probe-wal-ssts",
            "return",
        )
        .unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        let result = reader.get(b"key").await.unwrap_err();
        dbg!(&result);
        assert_eq!(
            result.to_string(),
            "Unavailable error: wal unavailable (io error)"
        );
    }

    #[tokio::test]
    async fn skip_wal_replay_should_not_see_wal_only_writes() {
        use crate::config::{FlushOptions, FlushType};

        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        // Create a DB and write some data, then flush memtable to L0 SSTs
        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let flushed_key = b"flushed_key";
        let flushed_value = b"flushed_value";
        db.put(flushed_key, flushed_value).await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // Write more data that stays in WAL (not flushed to L0)
        let wal_only_key = b"wal_only_key";
        let wal_only_value = b"wal_only_value";
        db.put(wal_only_key, wal_only_value).await.unwrap();
        // Only flush to WAL, not to L0 SSTs
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::Wal,
        })
        .await
        .unwrap();

        // Open a reader with skip_wal_replay=true
        let reader_options = DbReaderOptions {
            skip_wal_replay: true,
            ..DbReaderOptions::default()
        };
        let reader = test_provider
            .new_db_reader(reader_options.clone(), None, None)
            .await
            .unwrap();

        // Should see the L0 flushed data
        assert_eq!(
            reader.get(flushed_key).await.unwrap(),
            Some(Bytes::from_static(flushed_value))
        );

        // Should NOT see the WAL-only data
        assert_eq!(reader.get(wal_only_key).await.unwrap(), None);

        // After flushing memtable to L0, a NEW reader should see the data
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // Open a new reader - it should see the newly flushed data
        let reader2 = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();
        assert_eq!(
            reader2.get(wal_only_key).await.unwrap(),
            Some(Bytes::from_static(wal_only_value))
        );
    }

    #[tokio::test(start_paused = true)]
    async fn skip_wal_replay_should_be_respected_during_reestablish_checkpoint() {
        use crate::config::{FlushOptions, FlushType};

        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();

        // Write initial data and flush to L0 so the reader opens with this state
        db.put(b"key1", b"value1").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // Open reader with skip_wal_replay=true. The poller's first tick fires
        // immediately (during the next yield) and sees no manifest change.
        let reader_options = DbReaderOptions {
            manifest_poll_interval: Duration::from_millis(100),
            skip_wal_replay: true,
            ..DbReaderOptions::default()
        };
        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();

        // Capture checkpoint ID before the flush so the wait condition is not
        // affected by a race where the poller replaces the checkpoint during
        // the flush.
        let manifest_store = test_provider.manifest_store();
        let mut stored_manifest =
            StoredManifest::load(manifest_store, test_provider.system_clock.clone())
                .await
                .unwrap();
        let initial_checkpoint_id = stored_manifest
            .manifest()
            .core
            .checkpoints
            .first()
            .unwrap()
            .id;

        // Inject a failpoint on WAL probing before flushing so it is active
        // when the poller fires. With the buggy replay_new_wals=true,
        // reestablish_checkpoint resolves the last WAL file by probing WAL SSTs
        // and hits this failpoint. With the fix (replay_new_wals=false), the
        // WAL probe is skipped entirely.
        fail_parallel::cfg(
            Arc::clone(&test_provider.fp_registry),
            "probe-wal-ssts",
            "return",
        )
        .unwrap();

        // Write more data and flush to L0, changing the manifest's L0 state.
        // This makes should_reestablish_checkpoint() return true on the next poll.
        // Note: the writer uses its own TableStore (not the test_provider's),
        // so the failpoint above does not affect the writer's flush path.
        db.put(b"key2", b"value2").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // Wait for the manifest poller to see the changed L0 state and
        // reestablish the checkpoint. Without the fix, the poller crashes
        // on the WAL probing failpoint.
        let timeout = Duration::from_secs(5);
        let start = tokio::time::Instant::now();
        loop {
            assert!(
                start.elapsed() < timeout,
                "timed out waiting for checkpoint reestablishment"
            );
            let manifest = stored_manifest.refresh().await.unwrap();
            let current_checkpoint = manifest.core.checkpoints.first().unwrap();
            if current_checkpoint.id != initial_checkpoint_id {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // With the fix, the reader should still work (poller didn't crash).
        // Without the fix, the poller crashes and get() returns an error.
        let result = reader.get(b"key1").await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn skip_wal_replay_should_see_l0_data() {
        use crate::config::{FlushOptions, FlushType};

        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        // Create a DB and write data, then flush memtable to L0 SSTs
        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let key = b"test_key";
        let value = b"test_value";
        db.put(key, value).await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // Open a reader with skip_wal_replay=true
        let reader_options = DbReaderOptions {
            skip_wal_replay: true,
            ..DbReaderOptions::default()
        };
        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();

        // Should see the L0 data
        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(value))
        );
    }

    /// A manifest records the WAL files written since the last L0 flush in
    /// `next_wal_sst_id`. Opening a reader must not read them when WAL replay
    /// is skipped: that range is exactly the expensive one, since it grows
    /// with everything written between L0 flushes.
    #[tokio::test]
    async fn skip_wal_replay_should_not_read_wals_recorded_in_manifest() {
        let recording_store = Arc::new(test_utils::RecordingObjectStore::new(Arc::new(
            InMemory::new(),
        )));
        let object_store: Arc<dyn ObjectStore> = recording_store.clone();
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let flushed_key = b"flushed_key";
        let flushed_value = b"flushed_value";
        db.put(flushed_key, flushed_value).await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // Write data that stays in the WAL, then close without flushing the
        // memtable. Closing persists the manifest, so `next_wal_sst_id` covers
        // these WAL files while `replay_after_wal_id` stays at the last L0 flush.
        // The write must be awaited to durability first: closing without a
        // memtable flush does not flush the WAL, so an unawaited write would
        // race the flush interval and might never reach a WAL SST.
        let wal_only_key = b"wal_only_key";
        db.put(wal_only_key, b"wal_only_value").await.unwrap();
        db.close_with_options(CloseOptions::default().with_flush_type(Some(FlushType::Wal)))
            .await
            .unwrap();

        let core = test_provider
            .manifest_store()
            .read_latest_manifest()
            .await
            .unwrap()
            .manifest
            .core;
        assert!(
            core.replay_after_wal_id + 1 < core.next_wal_sst_id,
            "test needs a manifest that records live WAL files \
             [replay_after_wal_id={}, next_wal_sst_id={}]",
            core.replay_after_wal_id,
            core.next_wal_sst_id
        );

        recording_store.clear();
        let reader = test_provider
            .new_db_reader(
                DbReaderOptions {
                    skip_wal_replay: true,
                    ..DbReaderOptions::default()
                },
                None,
                None,
            )
            .await
            .unwrap();

        let wal_reads = recording_store
            .get_sst_types(false)
            .into_iter()
            .chain(recording_store.get_sst_types(true))
            .filter(|sst_type| *sst_type == Some(SstType::Wal))
            .count();
        assert_eq!(wal_reads, 0, "reader read WAL SSTs despite skip_wal_replay");

        assert_eq!(reader.get(wal_only_key).await.unwrap(), None);
        assert_eq!(
            reader.get(flushed_key).await.unwrap(),
            Some(Bytes::from_static(flushed_value))
        );
    }

    /// A checkpoint captures the WAL files that were durable when it was taken,
    /// so a pinned reader replays them by default. `skip_wal_replay` opts out of
    /// that read, at the cost of not seeing the checkpointed WAL writes.
    #[rstest]
    #[case(true, None)]
    #[case(false, Some(Bytes::from_static(b"wal_only_value")))]
    #[tokio::test]
    async fn skip_wal_replay_should_control_checkpoint_wal_reads(
        #[case] skip_wal_replay: bool,
        #[case] expected: Option<Bytes>,
    ) {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        db.put(b"flushed_key", b"flushed_value").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        // This write is only durable in the WAL, so the checkpoint references it
        // through the manifest's `next_wal_sst_id` rather than through L0. The
        // scope must be `Durable`: `All` would flush the memtable to L0 first,
        // leaving the checkpoint with no live WAL.
        let wal_only_key = b"wal_only_key";
        db.put(wal_only_key, b"wal_only_value").await.unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::Wal,
        })
        .await
        .unwrap();
        let checkpoint = db
            .create_checkpoint(CheckpointScope::Durable, &CheckpointOptions::default())
            .await
            .unwrap();
        db.close_with_options(CloseOptions::default().with_flush_type(Some(FlushType::Wal)))
            .await
            .unwrap();

        let core = test_provider
            .manifest_store()
            .read_manifest(checkpoint.manifest_id)
            .await
            .unwrap()
            .core;
        assert!(
            core.replay_after_wal_id + 1 < core.next_wal_sst_id,
            "test needs a checkpoint whose manifest records live WAL files \
             [replay_after_wal_id={}, next_wal_sst_id={}]",
            core.replay_after_wal_id,
            core.next_wal_sst_id
        );

        let reader = test_provider
            .new_db_reader(
                DbReaderOptions {
                    skip_wal_replay,
                    ..DbReaderOptions::default()
                },
                Some(checkpoint.id),
                None,
            )
            .await
            .unwrap();

        assert_eq!(reader.get(wal_only_key).await.unwrap(), expected);
    }

    struct TestProvider {
        object_store: Arc<dyn ObjectStore>,
        path: Path,
        fp_registry: Arc<FailPointRegistry>,
        system_clock: Arc<dyn SystemClock>,
        rand: Arc<DbRand>,
    }

    impl TestProvider {
        fn new(path: Path, object_store: Arc<dyn ObjectStore>) -> Self {
            let system_clock = Arc::new(DefaultSystemClock::new());
            let rand = Arc::new(DbRand::default());
            TestProvider {
                object_store,
                path,
                fp_registry: Arc::new(FailPointRegistry::new()),
                system_clock,
                rand,
            }
        }
    }

    impl TestProvider {
        async fn new_db(&self, options: Settings) -> Result<Db, crate::Error> {
            Db::builder(self.path.clone(), self.object_store.clone())
                .with_settings(options)
                .build()
                .await
        }

        async fn new_db_reader(
            &self,
            options: DbReaderOptions,
            checkpoint: Option<Uuid>,
            merge_operator: Option<MergeOperatorType>,
        ) -> Result<DbReader, SlateDBError> {
            let mode = checkpoint.map_or(DbReaderMode::ManagedCheckpoint, DbReaderMode::Checkpoint);
            DbReader::open_internal(
                self.manifest_store(),
                self.table_store(),
                self.wal_store(),
                mode,
                None,
                merge_operator,
                None,
                options,
                self.system_clock.clone(),
                self.rand.clone(),
                slatedb_common::metrics::MetricsRecorderHelper::noop(),
                None,
            )
            .await
        }
    }

    fn status_manager_for_core(core: &ManifestCore) -> DbStatusManager {
        DbStatusManager::new_with_initial_values(
            core.last_l0_seq,
            VersionedManifest::from_manifest(1, Manifest::initial(core.clone())),
            BTreeSet::default(),
        )
    }

    fn native_wal_reader(
        wal_store: &Arc<WalTableStore>,
        status_manager: &DbStatusManager,
    ) -> crate::wal::slatedb::reader::SlateDbWalReader {
        crate::wal::slatedb::reader::SlateDbWalReader::new_with_status_manager(
            Arc::clone(wal_store),
            status_manager,
            Arc::new(DefaultSystemClock::new()),
            SlateDbWalReaderOptions::default(),
        )
    }

    fn immutable_memtable(
        recent_flushed_wal_id: u64,
        entries: Vec<RowEntry>,
    ) -> Arc<ImmutableMemtable> {
        let table = WritableKVTable::new();
        for entry in entries {
            table.put(entry);
        }
        Arc::new(ImmutableMemtable::new(table, recent_flushed_wal_id))
    }

    async fn write_wal_sst(
        wal_store: Arc<WalTableStore>,
        wal_id: u64,
        entries: Vec<RowEntry>,
    ) -> Result<(), SlateDBError> {
        let mut builder = wal_store.table_builder();
        for entry in entries {
            builder.add(entry).await?;
        }
        let encoded_sst = builder.build().await?;
        wal_store.write_sst(wal_id.into(), &encoded_sst).await?;
        Ok(())
    }

    #[derive(Debug)]
    struct InputMemtable {
        recent_flushed_wal_id: u64,
        seqs: Vec<u64>,
    }

    impl InputMemtable {
        fn new(recent_flushed_wal_id: u64, seqs: Vec<u64>) -> Self {
            Self {
                recent_flushed_wal_id,
                seqs,
            }
        }

        fn build(&self) -> Arc<ImmutableMemtable> {
            immutable_memtable(
                self.recent_flushed_wal_id,
                self.seqs
                    .iter()
                    .map(|seq| {
                        let key = format!("key-{seq:020}");
                        let value = format!("value-{seq:020}");
                        RowEntry::new_value(key.as_bytes(), value.as_bytes(), *seq)
                    })
                    .collect(),
            )
        }
    }

    #[derive(Debug)]
    struct RebuildCheckpointCase {
        last_l0_seq: u64,
        tables: Vec<InputMemtable>,
        expected: Vec<InputMemtable>,
    }

    fn test_checkpoint(manifest_id: u64, clock: Arc<dyn SystemClock>) -> crate::Checkpoint {
        crate::Checkpoint {
            id: Uuid::new_v4(),
            manifest_id,
            expire_time: None,
            create_time: clock.now(),
            name: None,
        }
    }

    #[rstest]
    #[case::skips_table_when_last_seq_is_below_last_l0_seq(RebuildCheckpointCase {
        last_l0_seq: 10,
        tables: vec![InputMemtable::new(7, vec![7, 8, 9])],
        expected: vec![],
    })]
    #[case::skips_table_when_last_seq_equals_last_l0_seq(RebuildCheckpointCase {
        last_l0_seq: 10,
        tables: vec![InputMemtable::new(7, vec![10])],
        expected: vec![],
    })]
    #[case::keeps_entire_table_when_first_seq_is_just_after_last_l0_seq(RebuildCheckpointCase {
        last_l0_seq: 10,
        tables: vec![InputMemtable::new(7, vec![11, 12])],
        expected: vec![InputMemtable::new(7, vec![11, 12])],
    })]
    #[case::filters_table_when_first_seq_equals_last_l0_seq(RebuildCheckpointCase {
        last_l0_seq: 10,
        tables: vec![InputMemtable::new(7, vec![10, 11, 12])],
        expected: vec![InputMemtable::new(7, vec![11, 12])],
    })]
    #[case::filters_table_when_only_last_row_is_newer_than_last_l0_seq(RebuildCheckpointCase {
        last_l0_seq: 10,
        tables: vec![InputMemtable::new(7, vec![8, 9, 10, 11])],
        expected: vec![InputMemtable::new(7, vec![11])],
    })]
    #[case::preserves_order_across_keep_filter_and_skip_paths(RebuildCheckpointCase {
        last_l0_seq: 20,
        tables: vec![
            InputMemtable::new(9, vec![25, 26]),
            InputMemtable::new(8, vec![20, 21, 22]),
            InputMemtable::new(7, vec![18, 19, 20]),
            InputMemtable::new(6, vec![21, 23]),
        ],
        expected: vec![
            InputMemtable::new(9, vec![25, 26]),
            InputMemtable::new(8, vec![21, 22]),
            InputMemtable::new(6, vec![21, 23]),
        ],
    })]
    #[tokio::test]
    async fn rebuild_checkpoint_state_should_filter_existing_imm_memtables_by_last_l0_seq(
        #[case] case: RebuildCheckpointCase,
    ) {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_db_reader_rebuild_checkpoint_state_{}",
            Uuid::new_v4()
        ));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let manifest_store = test_provider.manifest_store();
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();
        let mut stored_manifest = StoredManifest::create_new_db(
            Arc::clone(&manifest_store),
            ManifestCore::new(),
            test_provider.system_clock.clone(),
        )
        .await
        .unwrap();

        // Seed the prior checkpoint state with IMMs.
        let input_tables: Vec<_> = case.tables.iter().map(InputMemtable::build).collect();
        let prior_state = ReaderState {
            manifest_id: stored_manifest.id(),
            checkpoint: Some(test_checkpoint(
                stored_manifest.id(),
                test_provider.system_clock.clone(),
            )),
            manifest: stored_manifest.manifest().clone(),
            imm_memtable: input_tables.iter().cloned().collect(),
            last_wal_id: 0,
            last_remote_persisted_seq: 0,
        };
        let next_wal_sst_id = input_tables
            .iter()
            .map(|table| table.recent_flushed_wal_id())
            .max()
            .unwrap_or(0)
            + 1;

        // Advance only the manifest fields that control the rebuild filter logic.
        // We also pin replay_after_wal_id to the last known WAL so these cases
        // exercise IMM filtering without attempting any fresh WAL replay.
        let mut dirty = stored_manifest.prepare_dirty().unwrap();
        dirty.value.core.last_l0_seq = case.last_l0_seq;
        dirty.value.core.next_wal_sst_id = next_wal_sst_id;
        dirty.value.core.replay_after_wal_id = next_wal_sst_id.saturating_sub(1);
        stored_manifest.update(dirty).await.unwrap();
        let new_manifest_id = stored_manifest.id();

        // Construct just enough DbReaderInner state to call rebuild_checkpoint_state()
        // directly. skip_wal_replay keeps the test scoped to the IMM retention logic.
        let oracle = Arc::new(DbReaderOracle::new(0, DbStatusManager::new(0)));
        let recorder = slatedb_common::metrics::MetricsRecorderHelper::noop();
        let reader = Reader::new(
            Arc::clone(&table_store),
            DbStats::new(&recorder),
            Arc::new(MonotonicClock::new(
                test_provider.system_clock.clone(),
                i64::MIN,
            )),
            oracle.clone(),
            None,
        );
        let status_manager = status_manager_for_core(&stored_manifest.manifest().core);
        let wal_reader = Arc::new(native_wal_reader(&wal_store, &status_manager));
        let inner = DbReaderInner {
            manifest_store,
            table_store,
            wal_reader,
            options: DbReaderOptions {
                skip_wal_replay: true,
                ..DbReaderOptions::default()
            },
            mode: DbReaderMode::ManagedCheckpoint,
            state: parking_lot::RwLock::new(Arc::new(prior_state)),
            system_clock: test_provider.system_clock.clone(),
            oracle,
            reader,
            status_manager,
            segment_extractor: None,
            rand: test_provider.rand.clone(),
            recorder,
            snapshots: SnapshotRegistry::new(),
        };

        let rebuilt_state = inner
            .rebuild_checkpoint_state(test_checkpoint(
                new_manifest_id,
                test_provider.system_clock.clone(),
            ))
            .await
            .unwrap();

        // The rebuilt checkpoint should reflect the new manifest.
        assert_eq!(rebuilt_state.manifest.core.last_l0_seq, case.last_l0_seq);
        assert_eq!(rebuilt_state.imm_memtable.len(), case.expected.len());

        for (rebuilt_table, expected_table) in
            rebuilt_state.imm_memtable.iter().zip(case.expected.iter())
        {
            let table = rebuilt_table.table();
            let mut iter = table.iter();
            let mut seqs = Vec::new();
            while let Some(entry) = iter.next_sync() {
                seqs.push(entry.seq);
            }

            // Every retained row must be strictly newer than the manifest's last L0 seq.
            assert_eq!(seqs, expected_table.seqs);
            assert!(seqs.iter().all(|seq| *seq > case.last_l0_seq));
            assert_eq!(
                rebuilt_table.recent_flushed_wal_id(),
                expected_table.recent_flushed_wal_id
            );

            // The filtered table's metadata should agree with the rows that survived.
            let metadata = rebuilt_table.table().metadata();
            assert_eq!(metadata.first_seq, *expected_table.seqs.first().unwrap());
            assert_eq!(metadata.last_seq, *expected_table.seqs.last().unwrap());
        }
    }

    fn build_db_reader_inner(
        test_provider: &TestProvider,
        current_core: &ManifestCore,
    ) -> DbReaderInner {
        let manifest_store = test_provider.manifest_store();
        let table_store = test_provider.table_store();
        let wal_store = test_provider.wal_store();
        let status_manager = status_manager_for_core(current_core);

        let prior_state = ReaderState {
            manifest_id: 1,
            checkpoint: Some(test_checkpoint(1, test_provider.system_clock.clone())),
            manifest: Manifest::initial(current_core.clone()),
            imm_memtable: VecDeque::from([immutable_memtable(
                1,
                vec![RowEntry::new_value(b"key", b"value", 10)],
            )]),
            last_wal_id: 1,
            last_remote_persisted_seq: 10,
        };

        let oracle = Arc::new(DbReaderOracle::new(0, DbStatusManager::new(0)));
        let recorder = slatedb_common::metrics::MetricsRecorderHelper::noop();
        let reader = Reader::new(
            Arc::clone(&table_store),
            DbStats::new(&recorder),
            Arc::new(MonotonicClock::new(
                test_provider.system_clock.clone(),
                i64::MIN,
            )),
            oracle.clone(),
            None,
        );
        let wal_reader = Arc::new(native_wal_reader(&wal_store, &status_manager));
        DbReaderInner {
            manifest_store,
            table_store,
            wal_reader,
            options: DbReaderOptions::default(),
            mode: DbReaderMode::ManagedCheckpoint,
            state: parking_lot::RwLock::new(Arc::new(prior_state)),
            system_clock: test_provider.system_clock.clone(),
            oracle,
            reader,
            status_manager,
            segment_extractor: None,
            rand: test_provider.rand.clone(),
            recorder,
            snapshots: SnapshotRegistry::new(),
        }
    }

    #[test]
    fn should_reestablish_checkpoint_when_latest_last_l0_seq_exceeds_last_remote_persisted_seq() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_db_reader_should_reestablish_checkpoint_{}",
            Uuid::new_v4()
        ));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));

        let mut current_core = ManifestCore::new();
        current_core.last_l0_seq = 10;
        current_core.next_wal_sst_id = 2;

        let inner = build_db_reader_inner(&test_provider, &current_core);

        assert!(!inner.should_reestablish_checkpoint(&current_core));

        let mut latest = current_core.clone();
        latest.last_l0_seq = 11;

        assert!(inner.should_reestablish_checkpoint(&latest));
    }

    #[test]
    fn should_reestablish_checkpoint_when_segments_differ() {
        // RFC-0024: per-segment compactions, drains, and segment-set changes
        // are invisible to the root-tree diff. Verify the segments comparison
        // fires on each of those shapes.
        use crate::{
            db_state::{SortedRun, SsTableHandle, SsTableId, SsTableInfo, SsTableView},
            format::sst::SST_FORMAT_VERSION_LATEST,
            manifest::{LsmTreeState, Segment},
        };

        fn view(seq: u64) -> SsTableView {
            SsTableView::identity(SsTableHandle::new(
                SsTableId::from(ulid::Ulid::from_parts(seq, 0)),
                SST_FORMAT_VERSION_LATEST,
                SsTableInfo::default(),
            ))
        }
        fn segment_with(prefix: &'static [u8], tree: LsmTreeState) -> Segment {
            Segment {
                prefix: Bytes::from_static(prefix),
                tree: Arc::new(tree),
            }
        }
        fn tree_l0(views: Vec<SsTableView>) -> LsmTreeState {
            LsmTreeState {
                last_compacted_l0_sst_view_id: None,
                last_compacted_l0_sst_id: None,
                l0: VecDeque::from(views),
                compacted: vec![],
            }
        }

        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_db_reader_segments_diff_{}",
            Uuid::new_v4()
        ));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));

        let baseline_segment = segment_with(b"hour=12/", tree_l0(vec![view(1)]));
        let mut current_core = ManifestCore::new();
        current_core.segment_extractor_name = Some("hour".into());
        current_core.segments = vec![baseline_segment.clone()];

        let inner = build_db_reader_inner(&test_provider, &current_core);

        // Identical segments → no refresh.
        assert!(!inner.should_reestablish_checkpoint(&current_core));

        // New segment appears.
        let mut latest = current_core.clone();
        latest
            .segments
            .push(segment_with(b"hour=13/", tree_l0(vec![view(2)])));
        assert!(
            inner.should_reestablish_checkpoint(&latest),
            "adding a segment should retire the snapshot"
        );

        // Segment's L0 changes in place (compaction within a segment).
        let mut latest = current_core.clone();
        latest.segments = vec![segment_with(b"hour=12/", tree_l0(vec![view(1), view(3)]))];
        assert!(
            inner.should_reestablish_checkpoint(&latest),
            "segment L0 change should retire the snapshot"
        );

        // Segment's compacted list changes (sorted-run added).
        let mut latest = current_core.clone();
        latest.segments = vec![segment_with(
            b"hour=12/",
            LsmTreeState {
                last_compacted_l0_sst_view_id: None,
                last_compacted_l0_sst_id: None,
                l0: VecDeque::from(vec![view(1)]),
                compacted: vec![SortedRun::new(0, [view(4)])],
            },
        )];
        assert!(
            inner.should_reestablish_checkpoint(&latest),
            "segment compacted change should retire the snapshot"
        );

        // Segment drained (watermark advances).
        let mut latest = current_core.clone();
        latest.segments = vec![segment_with(
            b"hour=12/",
            LsmTreeState {
                last_compacted_l0_sst_view_id: Some(ulid::Ulid::from_parts(99, 0)),
                last_compacted_l0_sst_id: None,
                l0: VecDeque::new(),
                compacted: vec![],
            },
        )];
        assert!(
            inner.should_reestablish_checkpoint(&latest),
            "segment drain marker should retire the snapshot"
        );
    }

    /// Segment fixtures for the drain tests: an SST view with id `id` holding keys `first` to
    /// `last`, and segment trees of such views.
    mod drain_fixtures {
        use std::{collections::VecDeque, sync::Arc};

        use bytes::Bytes;

        use crate::{
            db_state::{SortedRun, SsTableHandle, SsTableId, SsTableInfo, SsTableView},
            format::sst::SST_FORMAT_VERSION_LATEST,
            manifest::{LsmTreeState, ManifestCore, Segment},
        };

        pub(super) fn view(id: u64, first: &str, last: &str) -> SsTableView {
            SsTableView::identity(SsTableHandle::new(
                SsTableId::from(ulid::Ulid::from_parts(id, 0)),
                SST_FORMAT_VERSION_LATEST,
                SsTableInfo {
                    first_entry: Some(Bytes::copy_from_slice(first.as_bytes())),
                    last_entry: Some(Bytes::copy_from_slice(last.as_bytes())),
                    ..SsTableInfo::default()
                },
            ))
        }

        pub(super) fn run(id: u32, views: Vec<SsTableView>) -> SortedRun {
            SortedRun::new(id, views)
        }

        /// A segment tree; `watermark` is the newest L0 view id a compaction or drain took.
        pub(super) fn tree(
            watermark: Option<u64>,
            l0: Vec<SsTableView>,
            compacted: Vec<SortedRun>,
        ) -> LsmTreeState {
            LsmTreeState {
                last_compacted_l0_sst_view_id: watermark.map(|id| ulid::Ulid::from_parts(id, 0)),
                last_compacted_l0_sst_id: watermark.map(|id| ulid::Ulid::from_parts(id, 0)),
                l0: VecDeque::from(l0),
                compacted,
            }
        }

        pub(super) fn core(segments: Vec<(&'static str, LsmTreeState)>) -> ManifestCore {
            let mut core = ManifestCore::new();
            core.segment_extractor_name = Some("day".into());
            core.segments = segments
                .into_iter()
                .map(|(prefix, tree)| Segment {
                    prefix: Bytes::from_static(prefix.as_bytes()),
                    tree: Arc::new(tree),
                })
                .collect();
            core
        }

        /// Day 0 with two L0 views and a sorted run, and day 1 with one L0 view.
        pub(super) fn two_days() -> ManifestCore {
            core(vec![
                (
                    "day=0/",
                    tree(
                        Some(1),
                        vec![view(3, "day=0/c", "day=0/d"), view(2, "day=0/a", "day=0/b")],
                        vec![run(0, vec![view(1, "day=0/a", "day=0/z")])],
                    ),
                ),
                (
                    "day=1/",
                    tree(None, vec![view(4, "day=1/a", "day=1/b")], vec![]),
                ),
            ])
        }
    }

    /// Drains take L0 views or sorted runs out of a segment and add no sorted run; compactions
    /// add or change one (writing nothing, or moving views without rewriting them).
    #[test]
    fn drained_segments_should_tell_drains_from_compactions() {
        use super::drained_segments;
        use drain_fixtures::*;

        let prev = two_days();
        let day1 = || {
            (
                "day=1/",
                tree(None, vec![view(4, "day=1/a", "day=1/b")], vec![]),
            )
        };
        let drained = |new: ManifestCore| -> Vec<Bytes> { drained_segments(&prev, &new) };
        let day0 = vec![Bytes::from_static(b"day=0/")];

        assert!(drained(prev.clone()).is_empty(), "nothing changed");
        // The writer pruned the drained segment.
        assert_eq!(drained(core(vec![day1()])), day0);
        // A drain marker: the segment is empty, its watermark at the newest drained L0.
        assert_eq!(
            drained(core(vec![
                ("day=0/", tree(Some(3), vec![], vec![])),
                day1()
            ])),
            day0
        );
        // A drain that left an L0 view flushed after it was submitted.
        let late = view(5, "day=0/e", "day=0/e");
        assert_eq!(
            drained(core(vec![
                ("day=0/", tree(Some(3), vec![late.clone()], vec![])),
                day1()
            ])),
            day0
        );
        // A drain of the sorted run only, or of the L0 views only.
        let l0 = || vec![view(3, "day=0/c", "day=0/d"), view(2, "day=0/a", "day=0/b")];
        assert_eq!(
            drained(core(vec![("day=0/", tree(Some(1), l0(), vec![])), day1()])),
            day0
        );
        let run0 = || vec![run(0, vec![view(1, "day=0/a", "day=0/z")])];
        assert_eq!(
            drained(core(vec![
                ("day=0/", tree(Some(3), vec![], run0())),
                day1()
            ])),
            day0
        );
        // New L0 views alone drop nothing.
        let mut more = l0();
        more.insert(0, late.clone());
        assert!(drained(core(vec![("day=0/", tree(Some(1), more, run0())), day1()])).is_empty());

        // A compaction of the L0 views into a new sorted run.
        let compacted = vec![
            run(1, vec![view(6, "day=0/a", "day=0/d")]),
            run(0, vec![view(1, "day=0/a", "day=0/z")]),
        ];
        assert!(drained(core(vec![
            ("day=0/", tree(Some(3), vec![], compacted)),
            day1()
        ]))
        .is_empty());
        // A compaction of everything into the sorted run's id.
        let rewritten = vec![run(0, vec![view(7, "day=0/a", "day=0/z")])];
        assert!(drained(core(vec![
            ("day=0/", tree(Some(3), vec![], rewritten)),
            day1()
        ]))
        .is_empty());
        // A compaction that wrote nothing (every row deleted or expired).
        let empty = vec![run(0, vec![])];
        assert!(drained(core(vec![("day=0/", tree(Some(3), vec![], empty)), day1()])).is_empty());
        // A trivial move of the L0 views into a sorted run.
        let moved = vec![
            run(
                1,
                vec![view(2, "day=0/a", "day=0/b"), view(3, "day=0/c", "day=0/d")],
            ),
            run(0, vec![view(1, "day=0/a", "day=0/z")]),
        ];
        assert!(drained(core(vec![("day=0/", tree(Some(3), vec![], moved)), day1()])).is_empty());
        // A segment that was already an empty drain marker drops nothing more.
        let marker = core(vec![("day=0/", tree(Some(3), vec![], vec![])), day1()]);
        assert!(drained_segments(&marker, &core(vec![day1()])).is_empty());
    }

    /// The reader marks a drained segment's range changed, at the new state's sequence number
    /// and after its writes, and nothing for a compaction. A drain next to an L0 jump keeps the
    /// L0 ranges exact; a compaction next to one still marks everything.
    #[test]
    fn feed_write_observer_should_mark_drained_segments() {
        use crate::write_observer::{KeyRange, WriteObserver};
        use drain_fixtures::*;
        use std::ops::Bound;

        type OwnedRange = (Bound<Vec<u8>>, Bound<Vec<u8>>);
        #[derive(Debug, PartialEq)]
        enum Event {
            Write(u64),
            Mark(u64, Vec<OwnedRange>),
        }
        #[derive(Default)]
        struct Recorder(Vec<Event>);
        impl WriteObserver for Recorder {
            fn write(&mut self, seq: u64, _entries: &[RowEntry]) {
                self.0.push(Event::Write(seq));
            }
            fn mark_changed(&mut self, seq: u64, ranges: &[KeyRange<'_>]) {
                let owned = ranges
                    .iter()
                    .map(|r| (r.start.map(<[u8]>::to_vec), r.end.map(<[u8]>::to_vec)))
                    .collect();
                self.0.push(Event::Mark(seq, owned));
            }
        }
        let key = |k: &str| k.as_bytes().to_vec();
        let prefix = |p: &str, end: &str| (Bound::Included(key(p)), Bound::Excluded(key(end)));
        let all = (Bound::Unbounded, Bound::Unbounded);

        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!("/tmp/test_reader_drain_marks_{}", Uuid::new_v4()));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let inner = build_db_reader_inner(&test_provider, &two_days());
        // The reader's state holds a replayed row at seq 10, and its oracle is at 0, so each
        // fed state also replays a write at 10.
        let feed = |core: ManifestCore| -> Vec<Event> {
            let mut newer = ReaderState::clone(&inner.state.read());
            newer.manifest.core = core;
            let mut recorder = Recorder::default();
            inner.feed_write_observer(&newer, &mut recorder);
            recorder.0
        };
        let day1 = || {
            (
                "day=1/",
                tree(None, vec![view(4, "day=1/a", "day=1/b")], vec![]),
            )
        };

        // A drain: one mark of the segment's range, after the write.
        assert_eq!(
            feed(core(vec![day1()])),
            vec![
                Event::Write(10),
                Event::Mark(10, vec![prefix("day=0/", "day=00")])
            ]
        );
        assert_eq!(
            feed(core(vec![
                ("day=0/", tree(Some(3), vec![], vec![])),
                day1()
            ])),
            vec![
                Event::Write(10),
                Event::Mark(10, vec![prefix("day=0/", "day=00")])
            ]
        );
        // A compaction of the segment: no mark.
        let compacted = || {
            (
                "day=0/",
                tree(
                    Some(3),
                    vec![],
                    vec![
                        run(1, vec![view(6, "day=0/a", "day=0/d")]),
                        run(0, vec![view(1, "day=0/a", "day=0/z")]),
                    ],
                ),
            )
        };
        assert_eq!(
            feed(core(vec![compacted(), day1()])),
            vec![Event::Write(10)]
        );

        // An L0 flushed into day 1 at seq 20 that the reader did not replay, next to a drain of
        // day 0: the L0's own range, then the drained segment's.
        let flushed = || {
            (
                "day=1/",
                tree(
                    None,
                    vec![view(8, "day=1/c", "day=1/d"), view(4, "day=1/a", "day=1/b")],
                    vec![],
                ),
            )
        };
        let mut jump = core(vec![flushed()]);
        jump.last_l0_seq = 20;
        assert_eq!(
            feed(jump),
            vec![
                Event::Mark(
                    20,
                    vec![(
                        Bound::Included(key("day=1/c")),
                        Bound::Included(key("day=1/d"))
                    )]
                ),
                Event::Mark(20, vec![prefix("day=0/", "day=00")]),
            ]
        );
        // The same L0 next to a compaction of day 0: everything, once.
        let mut jump = core(vec![compacted(), flushed()]);
        jump.last_l0_seq = 20;
        assert_eq!(feed(jump), vec![Event::Mark(20, vec![all])]);
    }

    #[tokio::test]
    async fn should_record_metrics_with_recorder() {
        use slatedb_common::metrics::{lookup_metric_with_labels, DefaultMetricsRecorder};

        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_metrics");

        // Write data via Db so there's an SST to read from
        let db = Db::builder(path.clone(), Arc::clone(&object_store))
            .with_settings(Settings::default())
            .build()
            .await
            .unwrap();
        db.put(b"key1", b"value1").await.unwrap();
        db.flush().await.unwrap();
        db.close().await.unwrap();

        // Open a DbReader with a metrics recorder
        let metrics_recorder = Arc::new(DefaultMetricsRecorder::new());
        let reader = DbReader::builder(path, object_store)
            .with_metrics_recorder(metrics_recorder.clone())
            .build()
            .await
            .unwrap();

        // Verify that get_requests metric is incremented
        let val = reader.get(b"key1").await.unwrap();
        assert_eq!(val, Some(Bytes::from_static(b"value1")));
        assert_eq!(
            lookup_metric_with_labels(
                &metrics_recorder,
                crate::db_stats::REQUEST_COUNT,
                &[("op", "get")]
            ),
            Some(1)
        );
    }

    impl TestProvider {
        fn table_store(&self) -> Arc<TableStore> {
            Arc::new(TableStore::new_with_fp_registry(
                Arc::clone(&self.object_store),
                SsTableFormat::default(),
                PathResolver::from_root(self.path.clone()),
                Arc::clone(&self.fp_registry),
                None,
                TableStoreKind::Reader,
                BlockCachePolicy::default(),
            ))
        }

        fn wal_store(&self) -> Arc<WalTableStore> {
            Arc::new(WalTableStore::new_with_fp_registry(
                Arc::clone(&self.object_store),
                SsTableFormat::default(),
                PathResolver::from_root(self.path.clone()),
                Arc::clone(&self.fp_registry),
                TableStoreKind::Reader,
            ))
        }

        fn manifest_store(&self) -> Arc<ManifestStore> {
            Arc::new(ManifestStore::new(
                &self.path,
                Arc::clone(&self.object_store),
            ))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn db_reader_get_returns_correct_merge_result_after_reestablish_from_l0() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_db_reader_merge_reestablish_from_l0");
        let clock = Arc::new(MockSystemClock::new());

        let mut test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));
        test_provider.system_clock = clock.clone();

        let merge_operator: MergeOperatorType = Arc::new(test_utils::StringConcatMergeOperator);

        let db = Db::builder(path.clone(), Arc::clone(&object_store))
            .with_settings(Settings {
                flush_interval: None,
                compactor_options: None,
                garbage_collector_options: None,
                ..Settings::default()
            })
            .with_system_clock(clock.clone())
            .with_merge_operator(merge_operator.clone())
            .build()
            .await
            .unwrap();

        let key = b"k";

        // Phase A: make the reader recover merge operands from WAL into replayed IMMs.
        db.merge_with_options(
            key,
            b"a",
            &MergeOptions::default(),
            &WriteOptions {
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.merge_with_options(
            key,
            b"b",
            &MergeOptions::default(),
            &WriteOptions {
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::Wal,
        })
        .await
        .unwrap();

        let reader = test_provider
            .new_db_reader(
                DbReaderOptions {
                    manifest_poll_interval: Duration::from_millis(100),
                    checkpoint_lifetime: Duration::from_secs(30),
                    ..DbReaderOptions::default()
                },
                None,
                Some(merge_operator),
            )
            .await
            .unwrap();

        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(b"ab"))
        );
        assert!(
            !reader.inner.state.read().imm_memtable.is_empty(),
            "reader should have replayed WAL data into immutable memtables"
        );

        // Let the reader's immediate first ticker fire and settle before phase B.
        tokio::task::yield_now().await;

        // Phase B: write newer merge operands and flush the writer memtable to L0.
        db.merge_with_options(
            key,
            b"c",
            &MergeOptions::default(),
            &WriteOptions {
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.merge_with_options(
            key,
            b"d",
            &MergeOptions::default(),
            &WriteOptions {
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();

        let manifest_store = test_provider.manifest_store();
        let mut stored_manifest =
            StoredManifest::load(manifest_store, test_provider.system_clock.clone())
                .await
                .unwrap();

        let start = tokio::time::Instant::now();
        loop {
            let manifest = stored_manifest.refresh().await.unwrap();
            if manifest.core.tree.l0.len() == 1 {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "timed out waiting for writer manifest to include the L0 flush"
            );
            tokio::task::yield_now().await;
        }

        let timeout = Duration::from_secs(30);
        let start = tokio::time::Instant::now();
        loop {
            if reader.inner.state.read().manifest.core.tree.l0.len() == 1 {
                break;
            }
            // The reader poller may observe the pre-flush manifest on one tick and
            // only see the new L0 on a later poll. Keep advancing the mock clock
            // until the reader reestablishes from the updated manifest.
            clock.advance(Duration::from_millis(100)).await;
            assert!(
                start.elapsed() < timeout,
                "timed out waiting for reader to reestablish from the new manifest"
            );
            tokio::task::yield_now().await;
        }

        // Correct behavior: the reader should return the full merged value after reestablish.
        assert_eq!(
            reader.get(key).await.unwrap(),
            Some(Bytes::from_static(b"abcd"))
        );

        reader.close().await.unwrap();
        db.close().await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn should_subscribe_to_durable_seq_updates() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider
            .new_db(Settings {
                l0_sst_size_bytes: 256,
                ..Settings::default()
            })
            .await
            .unwrap();

        // Write initial data and flush so reader can see it.
        db.put(b"k1", b"v1").await.unwrap();
        db.flush().await.unwrap();

        let reader_options = DbReaderOptions {
            manifest_poll_interval: Duration::from_millis(10),
            ..DbReaderOptions::default()
        };
        let reader = test_provider
            .new_db_reader(reader_options, None, None)
            .await
            .unwrap();

        let mut rx = reader.subscribe();
        let initial_seq = rx.borrow().durable_seq;
        assert!(initial_seq > 0);

        // Write more data and flush.
        db.put(b"k2", b"v2").await.unwrap();
        db.flush().await.unwrap();

        // Wait for the reader's manifest poll to pick up the new data.
        tokio::time::sleep(Duration::from_millis(20)).await;

        rx.changed().await.unwrap();
        let updated_seq = rx.borrow().durable_seq;
        assert!(
            updated_seq > initial_seq,
            "durable_seq should advance: {} > {}",
            updated_seq,
            initial_seq
        );

        reader.close().await.unwrap();
        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn should_report_open_status() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let reader = test_provider
            .new_db_reader(DbReaderOptions::default(), None, None)
            .await
            .unwrap();

        assert_eq!(reader.status().close_reason, None);

        reader.close().await.unwrap();
        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn should_report_closed_status() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let reader = test_provider
            .new_db_reader(DbReaderOptions::default(), None, None)
            .await
            .unwrap();

        reader.close().await.unwrap();
        assert_eq!(reader.status().close_reason, Some(CloseReason::Clean));

        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn should_report_close_via_subscribe() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("/tmp/test_kv_store");
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));

        let db = test_provider.new_db(Settings::default()).await.unwrap();
        let reader = test_provider
            .new_db_reader(DbReaderOptions::default(), None, None)
            .await
            .unwrap();

        let mut rx = reader.subscribe();
        assert!(rx.borrow().close_reason.is_none());

        reader.close().await.unwrap();

        // The watch channel should report the close.
        rx.changed().await.unwrap();
        assert!(rx.borrow().close_reason.is_some());

        db.close().await.unwrap();
    }

    /// Builds a managed reader's inner state with no poller, so that a test drives the poller's
    /// steps itself.
    async fn reader_inner_without_poller(test_provider: &TestProvider) -> Arc<DbReaderInner> {
        let manifest_store = test_provider.manifest_store();
        let stored_manifest = StoredManifest::load(
            Arc::clone(&manifest_store),
            test_provider.system_clock.clone(),
        )
        .await
        .unwrap();
        Arc::new(
            DbReaderInner::new(
                manifest_store,
                test_provider.table_store(),
                test_provider.wal_store(),
                None,
                DbReaderOptions::default(),
                DbReaderMode::ManagedCheckpoint,
                None,
                None,
                test_provider.system_clock.clone(),
                test_provider.rand.clone(),
                slatedb_common::metrics::MetricsRecorderHelper::noop(),
                stored_manifest,
            )
            .await
            .unwrap(),
        )
    }

    #[tokio::test]
    async fn snapshot_should_wait_while_the_poller_removes_its_state_checkpoint() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!("/tmp/test_reader_snapshot_wait_{}", Uuid::new_v4()));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let db = test_provider.new_db(Settings::default()).await.unwrap();
        db.put(b"key", b"value").await.unwrap();
        db.flush().await.unwrap();
        let inner = reader_inner_without_poller(&test_provider).await;
        let checkpoint_id = inner.state.read().checkpoint.as_ref().unwrap().id;

        // No snapshot leases the checkpoint: the poller would remove it in its replacement write.
        assert!(!inner.snapshots.begin_replace(checkpoint_id));
        assert!(
            tokio::time::timeout(Duration::from_millis(50), inner.snapshot())
                .await
                .is_err(),
            "a snapshot of the retiring checkpoint's state must wait"
        );
        inner.snapshots.finish_replace(checkpoint_id, false, true);
        let snapshot = inner.snapshot().await.unwrap();
        assert_eq!(
            snapshot.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"value"))
        );

        // A leased checkpoint is kept: snapshots go on meanwhile.
        assert!(inner.snapshots.begin_replace(checkpoint_id));
        let second = inner.snapshot().await.unwrap();
        assert_eq!(second.seq(), snapshot.seq());
        inner.snapshots.finish_replace(checkpoint_id, true, true);
        assert_eq!(inner.snapshots.retained(), vec![checkpoint_id]);
        assert_eq!(inner.snapshots.min_seq(), Some(snapshot.seq()));
        drop((snapshot, second));
        assert_eq!(inner.snapshots.min_seq(), None);
        db.close().await.unwrap();
    }

    #[tokio::test]
    async fn snapshot_of_a_follow_latest_reader_should_take_no_lease() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_reader_snapshot_follow_{}",
            Uuid::new_v4()
        ));
        let test_provider = TestProvider::new(path.clone(), Arc::clone(&object_store));
        let db = test_provider.new_db(Settings::default()).await.unwrap();
        db.put(b"key", b"old").await.unwrap();
        db.flush().await.unwrap();
        let reader = DbReader::builder(path, Arc::clone(&object_store))
            .with_reader_mode(DbReaderMode::FollowLatest)
            .with_options(DbReaderOptions {
                manifest_poll_interval: Duration::from_secs(3600),
                ..DbReaderOptions::default()
            })
            .build()
            .await
            .unwrap();
        let snapshot = reader.snapshot().await.unwrap();
        assert!(!snapshot.has_lease());
        db.put(b"key", b"new").await.unwrap();
        db.flush().await.unwrap();
        // The poll at open may install the new state first.
        reader.refresh().await.unwrap();
        assert_eq!(
            snapshot.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"old"))
        );
        assert_eq!(
            reader.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"new"))
        );
        reader.close().await.unwrap();
        db.close().await.unwrap();
    }

    fn quiet_writer_settings() -> Settings {
        Settings {
            flush_interval: None,
            compactor_options: None,
            garbage_collector_options: None,
            ..Settings::default()
        }
    }

    async fn put_durable(db: &Db, value: &'static [u8]) {
        db.put(b"key", value).await.unwrap();
        db.flush().await.unwrap();
    }

    async fn flush_writer_memtable(db: &Db) {
        db.flush_with_options(FlushOptions {
            flush_type: FlushType::MemTable,
        })
        .await
        .unwrap();
    }

    /// What `DbReader::refresh` sends, handled by `poller` in the test's task.
    async fn refresh_by_hand(poller: &mut ManifestPoller) -> bool {
        let since = poller.inner.state.read().version();
        let (reply, result) = tokio::sync::oneshot::channel();
        poller
            .handle(DbReaderMessage::Refresh { since, reply })
            .await
            .unwrap();
        result.await.unwrap().unwrap()
    }

    async fn latest_value(inner: &DbReaderInner) -> Option<Bytes> {
        inner
            .get_with_options(b"key", &crate::config::ReadOptions::default())
            .await
            .unwrap()
    }

    /// `refresh` reports a newer state, and the store requests of one refresh, by kind and
    /// directory. The poller runs in the test's task, so no periodic poll interferes.
    #[tokio::test]
    async fn refresh_should_report_newer_states_and_count_its_store_requests() {
        let base: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!("/tmp/test_reader_refresh_{}", Uuid::new_v4()));
        let writer = TestProvider::new(path.clone(), Arc::clone(&base));
        let db = writer.new_db(quiet_writer_settings()).await.unwrap();
        put_durable(&db, b"1").await;
        let counting = Arc::new(CountingObjectStore::new(Arc::clone(&base), path.clone()));
        let counted: Arc<dyn ObjectStore> = counting.clone();
        let reader = TestProvider::new(path, counted);
        let inner = reader_inner_without_poller(&reader).await;
        let mut poller = ManifestPoller {
            inner: Arc::clone(&inner),
            write_observer: None,
        };

        counting.take();
        assert!(!refresh_by_hand(&mut poller).await);
        let nothing = counting.take();

        put_durable(&db, b"2").await;
        // The reader serves the state it holds until it polls.
        assert_eq!(latest_value(&inner).await, Some(Bytes::from_static(b"1")));
        counting.take();
        assert!(refresh_by_hand(&mut poller).await);
        let one_wal = counting.take();
        assert_eq!(latest_value(&inner).await, Some(Bytes::from_static(b"2")));

        flush_writer_memtable(&db).await;
        put_durable(&db, b"3").await;
        counting.take();
        assert!(refresh_by_hand(&mut poller).await);
        let new_manifest = counting.take();
        assert_eq!(latest_value(&inner).await, Some(Bytes::from_static(b"3")));
        assert!(!refresh_by_hand(&mut poller).await);

        // A live snapshot over a flush: the reader keeps its checkpoint, and deletes it at the
        // first poll after the snapshot drops.
        let snapshot = inner.snapshot().await.unwrap();
        flush_writer_memtable(&db).await;
        put_durable(&db, b"4").await;
        counting.take();
        assert!(refresh_by_hand(&mut poller).await);
        let kept = counting.take();
        assert_eq!(inner.snapshots.retained().len(), 1);
        assert_eq!(
            snapshot.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"3"))
        );
        drop(snapshot);
        counting.take();
        assert!(!refresh_by_hand(&mut poller).await);
        let released = counting.take();
        assert!(inner.snapshots.retained().is_empty());

        for (case, counts) in [
            ("nothing new", &nothing),
            ("one new WAL object", &one_wal),
            (
                "new manifest after an L0 flush, one new WAL object",
                &new_manifest,
            ),
            ("the same with a live snapshot", &kept),
            ("first poll after the snapshot drops", &released),
        ] {
            println!("refresh store requests, {case}: {counts:?}");
        }
        assert!(
            !nothing.keys().any(|kind| kind.starts_with("put")),
            "{nothing:?}"
        );
        assert_eq!(nothing.get("get wal"), None, "{nothing:?}");
        assert!(
            one_wal.get("get wal").is_some_and(|gets| *gets >= 1),
            "{one_wal:?}"
        );
        assert_eq!(one_wal.get("put manifest"), None, "{one_wal:?}");
        assert_eq!(
            new_manifest.get("put manifest"),
            Some(&1),
            "{new_manifest:?}"
        );
        assert_eq!(kept.get("put manifest"), Some(&1), "{kept:?}");
        assert_eq!(released.get("put manifest"), Some(&1), "{released:?}");
        db.close().await.unwrap();
    }

    /// `publish_state` installs the new state and advances the oracle together: while a read of
    /// the current state is in progress, the oracle does not report a sequence number above that
    /// state's, so no read pairs a newer `last_committed_seq` with an older state.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn publish_state_should_advance_the_oracle_with_the_state() {
        use crate::oracle::Oracle;
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_reader_publish_atomic_{}",
            Uuid::new_v4()
        ));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let db = test_provider.new_db(quiet_writer_settings()).await.unwrap();
        put_durable(&db, b"1").await;
        let inner = reader_inner_without_poller(&test_provider).await;

        let old_seq = inner.state.read().seq();
        assert_eq!(inner.oracle.last_committed_seq(), old_seq);
        let mut newer = ReaderState::clone(&inner.state.read());
        newer.last_remote_persisted_seq = old_seq + 5;
        let new_seq = newer.seq();
        assert!(new_seq > old_seq);

        // A read of the current state holds its lock while the poller publishes a newer one.
        let publisher = {
            let read_guard = inner.state.read();
            let publisher = {
                let inner = Arc::clone(&inner);
                std::thread::spawn(move || inner.publish_state(newer, false, None))
            };
            let deadline = std::time::Instant::now() + Duration::from_millis(300);
            while std::time::Instant::now() < deadline {
                assert_eq!(
                    inner.oracle.last_committed_seq(),
                    read_guard.seq(),
                    "the oracle advanced past the state a read still sees"
                );
                std::thread::yield_now();
            }
            publisher
        };
        publisher.join().unwrap();

        assert_eq!(inner.state.read().seq(), new_seq);
        assert_eq!(inner.oracle.last_committed_seq(), new_seq);
        db.close().await.unwrap();
    }

    /// A snapshot fails its reads once the reader's clock passes its checkpoint's expiry without
    /// a refresh, as after a stalled poller. Reads of the latest state go on, the next poll
    /// refreshes the checkpoint for new snapshots, and the lapsed snapshot stays failed.
    #[tokio::test]
    async fn snapshot_should_fail_once_its_checkpoint_expires_without_a_refresh() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!(
            "/tmp/test_reader_snapshot_expiry_{}",
            Uuid::new_v4()
        ));
        let clock = Arc::new(MockSystemClock::new());
        let mut test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let db = test_provider.new_db(quiet_writer_settings()).await.unwrap();
        put_durable(&db, b"1").await;
        test_provider.system_clock = clock.clone();
        let inner = reader_inner_without_poller(&test_provider).await;
        let mut poller = ManifestPoller {
            inner: Arc::clone(&inner),
            write_observer: None,
        };

        let stale = inner.snapshot().await.unwrap();
        assert_eq!(
            stale.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"1"))
        );
        clock
            .advance(DbReaderOptions::default().checkpoint_lifetime + Duration::from_secs(1))
            .await;
        let err = stale.get(b"key").await.unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::Unavailable);
        assert!(stale.scan(..).await.is_err());
        assert_eq!(latest_value(&inner).await, Some(Bytes::from_static(b"1")));

        poller.handle(DbReaderMessage::PollManifest).await.unwrap();
        let fresh = inner.snapshot().await.unwrap();
        assert_eq!(
            fresh.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"1"))
        );
        assert!(stale.get(b"key").await.is_err());
        db.close().await.unwrap();
    }

    /// The reader refreshes a checkpoint it kept for a live snapshot at half its lifetime, as it
    /// refreshes its own, so the snapshot reads past the checkpoint's first expiry time.
    #[tokio::test]
    async fn kept_checkpoint_should_be_refreshed_while_a_snapshot_leases_it() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!("/tmp/test_reader_kept_refresh_{}", Uuid::new_v4()));
        let clock = Arc::new(MockSystemClock::new());
        let mut test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let db = test_provider.new_db(quiet_writer_settings()).await.unwrap();
        put_durable(&db, b"1").await;
        test_provider.system_clock = clock.clone();
        let inner = reader_inner_without_poller(&test_provider).await;
        let mut poller = ManifestPoller {
            inner: Arc::clone(&inner),
            write_observer: None,
        };
        let snapshot = inner.snapshot().await.unwrap();
        let kept_id = inner.state.read().checkpoint.as_ref().unwrap().id;
        let first_expiry = inner
            .state
            .read()
            .checkpoint
            .as_ref()
            .unwrap()
            .expire_time
            .unwrap();

        flush_writer_memtable(&db).await;
        put_durable(&db, b"2").await;
        poller.handle(DbReaderMessage::PollManifest).await.unwrap();
        assert_eq!(inner.snapshots.retained(), vec![kept_id]);

        let lifetime = DbReaderOptions::default().checkpoint_lifetime;
        clock.advance(lifetime / 2 + Duration::from_secs(1)).await;
        poller.handle(DbReaderMessage::PollManifest).await.unwrap();
        let manifest = test_provider
            .manifest_store()
            .read_latest_manifest()
            .await
            .unwrap();
        let checkpoints = &manifest.manifest.core.checkpoints;
        assert_eq!(checkpoints.len(), 2, "the reader's own and the kept one");
        let kept = checkpoints
            .iter()
            .find(|checkpoint| checkpoint.id == kept_id)
            .unwrap();
        assert!(kept.expire_time.unwrap() > first_expiry);

        clock.advance(lifetime / 2).await;
        assert!(clock.now() > first_expiry);
        assert_eq!(
            snapshot.get(b"key").await.unwrap(),
            Some(Bytes::from_static(b"1"))
        );
        db.close().await.unwrap();
    }

    /// A snapshot of a state whose current checkpoint is gone fails its reads, also when taken
    /// after the reader found the checkpoint gone.
    #[tokio::test]
    async fn snapshot_should_fail_once_the_current_checkpoint_is_gone() {
        let object_store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from(format!("/tmp/test_reader_snapshot_gone_{}", Uuid::new_v4()));
        let test_provider = TestProvider::new(path, Arc::clone(&object_store));
        let db = test_provider.new_db(quiet_writer_settings()).await.unwrap();
        put_durable(&db, b"1").await;
        let inner = reader_inner_without_poller(&test_provider).await;
        let mut poller = ManifestPoller {
            inner: Arc::clone(&inner),
            write_observer: None,
        };
        let held = inner.snapshot().await.unwrap();
        let checkpoint_id = inner.state.read().checkpoint.as_ref().unwrap().id;
        let mut stored_manifest = StoredManifest::load(
            test_provider.manifest_store(),
            test_provider.system_clock.clone(),
        )
        .await
        .unwrap();
        stored_manifest
            .delete_checkpoint(checkpoint_id)
            .await
            .unwrap();

        poller.handle(DbReaderMessage::PollManifest).await.unwrap();
        assert!(held.get(b"key").await.is_err());
        // Until the reader replaces its checkpoint, new snapshots of the state fail too.
        let later = inner.snapshot().await.unwrap();
        assert!(later.get(b"key").await.is_err());
        assert_eq!(latest_value(&inner).await, Some(Bytes::from_static(b"1")));
        db.close().await.unwrap();
    }

    /// An object store that counts requests by kind and by the database directory they reach.
    #[derive(Debug)]
    struct CountingObjectStore {
        inner: Arc<dyn ObjectStore>,
        root: String,
        counts: parking_lot::Mutex<BTreeMap<String, u64>>,
    }

    impl CountingObjectStore {
        fn new(inner: Arc<dyn ObjectStore>, root: Path) -> Self {
            Self {
                inner,
                root: root.to_string(),
                counts: parking_lot::Mutex::new(BTreeMap::new()),
            }
        }

        fn count(&self, kind: &str, location: Option<&Path>) {
            let directory = location
                .and_then(|location| {
                    location
                        .as_ref()
                        .strip_prefix(self.root.as_str())
                        .and_then(|rest| rest.trim_start_matches('/').split('/').next())
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            let name = if directory.is_empty() {
                kind.to_owned()
            } else {
                format!("{kind} {directory}")
            };
            *self.counts.lock().entry(name).or_default() += 1;
        }

        /// The counts since the last call.
        fn take(&self) -> BTreeMap<String, u64> {
            std::mem::take(&mut *self.counts.lock())
        }
    }

    impl std::fmt::Display for CountingObjectStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingObjectStore({})", self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingObjectStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.count("put", Some(location));
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.count("put", Some(location));
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            let kind = if options.head { "head" } else { "get" };
            self.count(kind, Some(location));
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.count("delete", None);
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.count("list", prefix);
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.count("list", prefix);
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.count("list", prefix);
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.count("copy", Some(to));
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::RenameOptions,
        ) -> object_store::Result<()> {
            self.count("rename", Some(to));
            self.inner.rename_opts(from, to, options).await
        }
    }
}
