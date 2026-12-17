"""Shared code for the Qwen job-failure RCA fine-tune.

Pure Python (no Spark / torch): taxonomy, synthetic data generator,
prediction parsing and scoring. Imported by the two Databricks notebooks,
and runnable on its own:

    python rca_common.py --out ./data --train 3000 --val 300 --test 600

Writes train.jsonl, valid.jsonl and test.jsonl (the names mlx-lm expects).
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

SYSTEM_PROMPT = (
    "You are a Databricks reliability engineer. Given the context and log tail of a "
    "failed job run, return ONLY a JSON object with keys: category, root_cause, "
    "evidence, remediation, retryable. `category` must be one of the allowed labels. "
    "`evidence` must be copied verbatim from the log. `retryable` is true only if a "
    "plain re-run is likely to succeed without any change. Label the root cause, not a "
    "downstream symptom; ignore errors that were retried successfully; use UNKNOWN when "
    "the log shows no decisive error."
)

# Each category: retryable flag, error variants (LAST variant is held out of
# train/val and only appears in the test "unseen" slice), cause, fix.
TAXONOMY = {
    "DRIVER_OOM": dict(
        retryable=False,
        variants=[
            "java.lang.OutOfMemoryError: Java heap space\n\tat org.apache.spark.sql.execution.SparkPlan.executeCollect(SparkPlan.scala:{ln})",
            "The spark driver has stopped unexpectedly and is restarting. Your notebook will be automatically reattached.",
            "org.apache.spark.SparkException: Job aborted due to stage failure: Total size of serialized results of {n} tasks ({gb}.0 GiB) is bigger than spark.driver.maxResultSize 4.0 GiB",
            "java.lang.OutOfMemoryError: GC overhead limit exceeded\n\tat org.apache.spark.sql.Dataset.collectToPython(Dataset.scala:{ln})",
            "Driver is up but is not responsive, likely due to GC.",
        ],
        cause="The driver ran out of memory in task {task}, most likely from pulling a large result set onto the driver (collect/toPandas/broadcast).",
        fix="Stop collecting large data to the driver: write results to a table instead, or raise driver memory and spark.driver.maxResultSize if the collect is unavoidable.",
    ),
    "EXECUTOR_OOM": dict(
        retryable=False,
        variants=[
            "org.apache.spark.SparkException: Job aborted due to stage failure: Task {t} in stage {s}.0 failed 4 times, most recent failure: Lost task {t}.3 in stage {s}.0 (TID {tid}) (10.{a}.{b}.{c} executor {ex}): ExecutorLostFailure (executor {ex} exited caused by one of the running tasks) Reason: Command exited with code 137",
            "Lost task {t}.3 in stage {s}.0 (TID {tid}) (executor {ex}): java.lang.OutOfMemoryError: Java heap space\n\tat org.apache.spark.sql.execution.joins.UnsafeHashedRelation$.apply(HashedRelation.scala:{ln})",
            "org.apache.spark.memory.SparkOutOfMemoryError: Unable to acquire {n} bytes of memory, got 0",
            "org.apache.spark.shuffle.FetchFailedException: Failed to connect to /10.{a}.{b}.{c}:4048 after executor {ex} was killed: exit code 137 (OOMKilled)",
            "Python worker exited unexpectedly (crashed): MemoryError in pandas UDF `{udf}` on executor {ex}",
        ],
        cause="Executors ran out of memory in stage {s}, typically from a skewed join or aggregation, or oversized partitions.",
        fix="Raise spark.sql.shuffle.partitions or enable AQE skew-join handling, repartition on the join key, or move to a larger-memory worker type.",
    ),
    "SCHEMA_MISMATCH": dict(
        retryable=False,
        variants=[
            "org.apache.spark.sql.AnalysisException: A schema mismatch detected when writing to the Delta table {table}. To enable schema migration using DataFrameWriter, set option mergeSchema to true.",
            "[DELTA_FAILED_TO_MERGE_FIELDS] Failed to merge fields '{col}' and '{col}'. Failed to merge incompatible data types StringType and LongType",
            "com.databricks.sql.transaction.tahoe.DeltaAnalysisException: Cannot write to '{table}', not enough data columns; target table has {n} column(s) but the inserted data has {m} column(s)",
            "org.apache.spark.sql.AnalysisException: Cannot up cast {col} from \"STRING\" to \"INT\".",
            "org.apache.spark.SparkException: [FAILED_READ_FILE.PARQUET_COLUMN_DATA_TYPE_MISMATCH] Error while reading file {path}. Data type mismatches when reading Parquet column {col}. Expected Spark type bigint, actual Parquet type BINARY.",
        ],
        cause="The incoming data's schema no longer matches {table}: a column was added, dropped or retyped upstream.",
        fix="Confirm the upstream schema change is intended, then evolve the target schema (mergeSchema or ALTER TABLE) or cast the column explicitly before the write.",
    ),
    "MISSING_OBJECT": dict(
        retryable=False,
        variants=[
            "[TABLE_OR_VIEW_NOT_FOUND] The table or view `{table}` cannot be found. Verify the spelling and correctness of the schema and catalog.",
            "[PATH_NOT_FOUND] Path does not exist: {path}",
            "java.io.FileNotFoundException: No such file or directory: {path}",
            "[SCHEMA_NOT_FOUND] The schema `{catalog}.{schema}` cannot be found.",
            "FileReadException: Error while reading file {path}. A file referenced in the transaction log cannot be found. This occurs when data has been manually deleted from the file system rather than using the table `DELETE` statement.",
        ],
        cause="Task {task} references a table, schema or path that does not exist: it was never produced, or was renamed, dropped or deleted.",
        fix="Check whether the upstream job that produces the object ran, and whether it was renamed or dropped; restore it or correct the reference.",
    ),
    "PERMISSION_DENIED": dict(
        retryable=False,
        variants=[
            "[INSUFFICIENT_PERMISSIONS] Insufficient privileges: User does not have SELECT on Table '{table}'.",
            "PERMISSION_DENIED: User '{user}' does not have USE CATALOG on Catalog '{catalog}'.",
            "java.nio.file.AccessDeniedException: {path}: getFileStatus on {path}: com.amazonaws.services.s3.model.AmazonS3Exception: Forbidden; Status Code: 403; Error Code: 403 Forbidden",
            "PERMISSION_DENIED: User '{user}' does not have MODIFY on Table '{table}'.",
            "[UNAUTHORIZED_ACCESS] Unauthorized access: PERMISSION_DENIED: User does not have READ FILES on External Location '{loc}'.",
        ],
        cause="The job's run-as identity lacks a required privilege on the object it tried to access.",
        fix="Grant the missing privilege to the run-as principal (or its group) in Unity Catalog or the cloud IAM policy, or check whether a grant was recently revoked.",
    ),
    "LIBRARY_ERROR": dict(
        retryable=False,
        variants=[
            "ModuleNotFoundError: No module named '{lib}'",
            "Library installation attempted on the driver node of cluster {cid} and failed. Cannot install pypi package {lib}=={ver}: ERROR: No matching distribution found for {lib}=={ver}",
            "ImportError: cannot import name '{sym}' from '{lib}' (/databricks/python3/lib/python3.11/site-packages/{lib}/__init__.py)",
            "ERROR: Cannot install {lib}=={ver} because these package versions have conflicting dependencies.",
            "java.lang.NoClassDefFoundError: com/{org}/{lib}/Client",
        ],
        cause="A required library is missing, failed to install, or is at an incompatible version on the job cluster.",
        fix="Pin the library and its version in the task's dependencies (or the cluster policy) and verify it is compatible with the runtime version.",
    ),
    "CLUSTER_START_FAILURE": dict(
        retryable=True,
        variants=[
            "Cluster {cid} failed to start: AWS_INSUFFICIENT_INSTANCE_CAPACITY_FAILURE: We currently do not have sufficient {node} capacity in the Availability Zone you requested",
            "Cluster {cid} failed to start: BOOTSTRAP_TIMEOUT: bootstrap timed out waiting for instances to become ready",
            "Run failed with error message: Cluster {cid} was terminated. Reason: CLOUD_PROVIDER_LAUNCH_FAILURE (SERVICE_FAULT): Server.InternalError",
            "Cluster {cid} failed to start: SPARK_STARTUP_FAILURE: Spark failed to start: Driver failed to start in time",
            "Cluster {cid} failed to start: CONTAINER_LAUNCH_FAILURE: Failed to launch container on instance, transient control plane error",
        ],
        cause="The job cluster never came up: the cloud provider or control plane could not provision or bootstrap the instances.",
        fix="Re-run the job; if it recurs, allow fallback instance types or zones (auto-AZ) or use an instance pool.",
    ),
    "SPOT_PREEMPTION": dict(
        retryable=True,
        variants=[
            "Cluster {cid} was terminated. Reason: SPOT_INSTANCE_TERMINATION: Server.SpotInstanceTermination: Spot instance termination",
            "ExecutorLostFailure (executor {ex} exited unrelated to the running tasks) Reason: Worker decommissioned: spot instance {iid} reclaimed by cloud provider",
            "The driver node was lost: instance {iid} received spot interruption notice",
            "org.apache.spark.SparkException: Job aborted due to stage failure: FetchFailed for shuffle {s}: executor {ex} decommissioned (spot preemption)",
            "Lost {n} of {m} workers to spot reclamation within 5 minutes; stage {s} exceeded max consecutive failures",
        ],
        cause="Spot instances backing the cluster were reclaimed by the cloud provider mid-run.",
        fix="Re-run the job; for critical jobs keep the driver on-demand and use spot with on-demand fallback for workers.",
    ),
    "TIMEOUT": dict(
        retryable=False,
        variants=[
            "Run failed with error message: Timed out after {secs}s. The run exceeded the configured timeout_seconds.",
            "Task {task} was cancelled: run duration exceeded job-level timeout of {mins} minutes",
            "org.apache.spark.SparkException: Could not execute broadcast in 300 secs. You can increase the timeout for broadcasts via spark.sql.broadcastTimeout",
            "java.util.concurrent.TimeoutException: Futures timed out after [{secs} seconds]",
            "Notebook exited: Command exceeded max execution duration and was cancelled by the job scheduler",
        ],
        cause="Task {task} ran longer than its configured limit, which points to data-volume growth or a performance regression rather than a crash.",
        fix="Compare input volume and stage durations with recent successful runs, tune the slow stage, and only then raise the timeout.",
    ),
    "CONCURRENT_WRITE_CONFLICT": dict(
        retryable=True,
        variants=[
            "io.delta.exceptions.ConcurrentAppendException: Files were added to the root of the table by a concurrent update. Please try the operation again.",
            "io.delta.exceptions.ConcurrentDeleteReadException: This transaction attempted to read one or more files that were deleted by a concurrent update.",
            "io.delta.exceptions.ConcurrentWriteException: A concurrent transaction has written new data since the current transaction read the table {table}.",
            "io.delta.exceptions.MetadataChangedException: The metadata of the Delta table has been changed by a concurrent update.",
            "io.delta.exceptions.ConcurrentTransactionException: multiple streaming queries are using the same checkpoint location {path}",
        ],
        cause="Another writer committed a conflicting transaction to the same Delta table while this task was running.",
        fix="Re-run the task; to prevent recurrence, stagger the overlapping jobs or make the write conditions disjoint by partition.",
    ),
    "DATA_QUALITY": dict(
        retryable=False,
        variants=[
            "AssertionError: row count check failed for {table}: expected >= {m}, got 0",
            "[DELTA_NOT_NULL_CONSTRAINT_VIOLATED] NOT NULL constraint violated for column: {col}.",
            "Expectation '{cname}' failed: {n} rows violated ({col} IS NOT NULL). Flow configured with ON VIOLATION FAIL UPDATE.",
            "[MALFORMED_RECORD_IN_PARSING] Malformed records are detected in record parsing: {path}. Parse Mode: FAILFAST.",
            "org.apache.spark.SparkNumberFormatException: [CAST_INVALID_INPUT] The value 'N/A' of the type \"STRING\" cannot be cast to \"DOUBLE\" because it is malformed.",
        ],
        cause="The input data violated a quality rule or contained malformed or missing values; the code and infrastructure behaved as designed.",
        fix="Inspect and quarantine the offending records at the source, fix or backfill upstream, then re-run; do not relax the check without the data owner's sign-off.",
    ),
    "CODE_BUG": dict(
        retryable=False,
        variants=[
            "NameError: name '{var}' is not defined",
            "[UNRESOLVED_COLUMN.WITH_SUGGESTION] A column, variable, or function parameter with name `{col}` cannot be resolved. Did you mean one of the following? [`{col2}`, `{col3}`]",
            "TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'",
            "[PARSE_SYNTAX_ERROR] Syntax error at or near '{tok}'. SQLSTATE: 42601",
            "KeyError: '{var}'",
            "AttributeError: 'DataFrame' object has no attribute '{var}'",
        ],
        cause="Task {task} failed on a defect in the job's own code or SQL, not on data or infrastructure.",
        fix="Fix the failing statement, check the most recent change to the notebook or repo, and add a test that covers this path.",
    ),
    "EXTERNAL_DEPENDENCY": dict(
        retryable=True,
        variants=[
            "com.microsoft.sqlserver.jdbc.SQLServerException: The TCP/IP connection to the host {host}, port 1433 has failed. Error: \"Connection timed out\"",
            "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='{host}', port=443): Max retries exceeded with url: /api/v2/{ep}",
            "requests.exceptions.HTTPError: 503 Server Error: Service Unavailable for url: https://{host}/api/v2/{ep}",
            "org.apache.kafka.common.errors.TimeoutException: Failed to update metadata after 60000 ms. Broker {host}:9092 not available",
            "java.net.UnknownHostException: {host}",
        ],
        cause="An external system the task depends on ({host}) was unreachable or unavailable.",
        fix="Check the health of the external system and network path, then re-run; add retries with backoff around the call.",
    ),
    "CREDENTIAL_EXPIRED": dict(
        retryable=False,
        variants=[
            "com.amazonaws.services.securitytoken.model.ExpiredTokenException: The security token included in the request is expired",
            "requests.exceptions.HTTPError: 401 Client Error: Unauthorized for url: https://{host}/api/v2/{ep}",
            "Secret does not exist with scope: {scope} and key: {key}",
            "java.sql.SQLException: Login failed for user '{user}'. Reason: The password of the account has expired.",
            "invalid_client: The provided client secret keys for app '{app}' are expired.",
        ],
        cause="A credential, token or secret used by the task is expired, rotated or missing.",
        fix="Rotate or restore the credential in the secret scope and confirm the job reads the current version; add expiry monitoring.",
    ),
    # No decisive error in the log tail: the model must say so instead of guessing.
    "UNKNOWN": dict(
        retryable=False,
        variants=[
            "Run failed with error message: Task {task} failed. See logs for details.",
            "Task {task} failed with exit code 1",
            "Job run ended in state FAILED: task {task} did not complete",
            "Run result unavailable: job failed with error message: Unexpected failure. Please try again later or contact support.",
        ],
        cause="The log tail contains no decisive error for task {task}: only a generic failure is reported.",
        fix="Pull the full driver and executor logs and the run's event log for this task before classifying; do not act on this excerpt alone.",
    ),
}
CATEGORIES = list(TAXONOMY)

# Cascades: root category -> (symptom category, symptom variant index). The symptom
# is a real-looking error from ANOTHER category that appears LATER in the log.
# The correct label is always the root. Only "seen" variant indexes are used here.
CASCADES = {
    "SPOT_PREEMPTION": [("TIMEOUT", 0), ("TIMEOUT", 1)],
    "CLUSTER_START_FAILURE": [("TIMEOUT", 1)],
    "EXECUTOR_OOM": [("TIMEOUT", 0), ("TIMEOUT", 3)],
    "DRIVER_OOM": [("CODE_BUG", 0)],  # driver restart wipes notebook state
    "MISSING_OBJECT": [("CODE_BUG", 0), ("DATA_QUALITY", 0)],
    "LIBRARY_ERROR": [("CODE_BUG", 0), ("CODE_BUG", 4)],
    "EXTERNAL_DEPENDENCY": [("DATA_QUALITY", 0), ("TIMEOUT", 3)],
    "CREDENTIAL_EXPIRED": [("EXTERNAL_DEPENDENCY", 1), ("DATA_QUALITY", 0)],
    "SCHEMA_MISMATCH": [("DATA_QUALITY", 0)],
    "PERMISSION_DENIED": [("DATA_QUALITY", 0), ("CODE_BUG", 0)],
    "CONCURRENT_WRITE_CONFLICT": [("DATA_QUALITY", 0)],
}
CASCADE_NOTE = " The later error in the log is a downstream symptom of this, not a separate cause."

_TABLES = ["orders_daily", "payments", "customer_dim", "store_sales", "auth_events", "alerts_enriched", "vendor_ref", "orders_stg"]
_COLS = ["customer_id", "order_amount", "order_date", "store_id", "event_ts", "sku_code", "status_cd", "updated_at"]
_LIBS = ["pyarrow", "great_expectations", "snowflake", "pydantic", "openpyxl", "confluent_kafka"]
_HOSTS = ["erp-db.internal.example.com", "api.vendor-feed.example.com", "kafka-03.internal.example.com", "pricing-svc.internal.example.com"]
_USERS = ["svc-etl-prod", "svc-analytics", "sp-ingest-01", "jdoe@example.com"]
_NODES = ["i3.xlarge", "r5d.2xlarge", "m5d.4xlarge", "g5.xlarge"]
_TASKS = ["ingest_raw", "transform_silver", "build_gold", "dq_checks", "export_feed", "merge_upsert", "score_model"]
_JOBS = ["orders_nightly", "inventory_hourly_sync", "customer_360_refresh", "sales_rollup", "threat_feed_ingest", "finance_close"]

# Benign noise. Some lines deliberately contain keywords from other categories.
_DISTRACTORS = [
    "INFO DriverCorral: Starting python REPL for notebook",
    "INFO SparkContext: Running Spark version 3.5.2",
    "WARN SparkConf: The configuration key 'spark.sql.adaptive.skewJoin.enabled' is set explicitly",
    "INFO DeltaLog: Loading version {n} of table {table}",
    "WARN TaskSetManager: Lost task 0.0 in stage {s}.0 (TID {tid}): TaskKilled (another attempt succeeded)",
    "INFO InstanceManager: node {iid} is a spot instance (bid 100% of on-demand)",
    "WARN HiveConf: HiveConf of name hive.metastore.timeout does not exist",
    "INFO LibraryManager: Installed library {lib} on cluster {cid}",
    "WARN GarbageCollectionMonitor: full GC took 2.1s on driver",
    "INFO SecretsUtils: Fetched secret scope={scope} key={key}",
    "WARN RetryingHMSHandler: connection reset, retrying (1/3)... succeeded",
    "INFO UnityCatalog: resolved securable {table} for principal {user}",
    "INFO OptimisticTransaction: Committed delta #{n} to {table}",
    "WARN SchemaUtils: column {col2} is nullable in source but not in target (allowed)",
    "INFO Executor: Finished task {t}.0 in stage {s}.0 (TID {tid}). {n} bytes result sent to driver",
]
_FRAMES = [
    "\tat org.apache.spark.scheduler.DAGScheduler.failJobAndIndependentStages(DAGScheduler.scala:{ln})",
    "\tat org.apache.spark.sql.execution.QueryExecution.assertAnalyzed(QueryExecution.scala:{ln})",
    "\tat com.databricks.backend.daemon.driver.DriverLocal.execute(DriverLocal.scala:{ln})",
    "  File \"/Workspace/Repos/prod/pipelines/{task}.py\", line {ln}, in run",
    "\tat py4j.GatewayConnection.run(GatewayConnection.java:{ln})",
]


def _ctx(rng):
    catalog = rng.choice(["main", "prod", "analytics", "sec_ops"])
    schema = rng.choice(["bronze", "silver", "gold", "sales", "ops", "finance"])
    tbl = rng.choice(_TABLES)
    cols = rng.sample(_COLS, 3)
    return dict(
        catalog=catalog, schema=schema, table=f"{catalog}.{schema}.{tbl}",
        col=cols[0], col2=cols[1], col3=cols[2],
        path=f"s3://dl-{catalog}-{rng.randint(1, 9)}/{schema}/{tbl}/dt=2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}/part-{rng.randint(0, 999):05d}.parquet",
        loc=f"s3://dl-{catalog}-ext/{schema}", user=rng.choice(_USERS), lib=rng.choice(_LIBS),
        ver=f"{rng.randint(0, 5)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}", sym=rng.choice(["Client", "validate", "connect", "Schema"]),
        org=rng.choice(["acme", "vendorx", "datatools"]), host=rng.choice(_HOSTS), ep=rng.choice(["prices", "customers/export", "feeds/latest"]),
        scope=rng.choice(["etl-prod", "vendor-keys", "jdbc"]), key=rng.choice(["api-token", "db-password", "client-secret"]),
        app=f"app-{rng.randint(100, 999)}", cid=f"{rng.randint(1000, 9999)}-{rng.randint(100000, 999999)}-{rng.choice('abcdefgh')}{rng.randint(10, 99)}xyz",
        iid=f"i-0{rng.getrandbits(48):012x}", node=rng.choice(_NODES), ex=rng.randint(1, 40), t=rng.randint(0, 400),
        s=rng.randint(1, 90), tid=rng.randint(100, 99999), ln=rng.randint(40, 2900), n=rng.randint(12, 5000),
        m=rng.randint(2, 60), gb=rng.randint(5, 40), secs=rng.choice([1800, 3600, 7200, 14400]), mins=rng.choice([30, 60, 120, 240]),
        a=rng.randint(0, 255), b=rng.randint(0, 255), c=rng.randint(2, 254), task=rng.choice(_TASKS),
        udf=rng.choice(["score_rows", "normalize_sku", "parse_payload"]), var=rng.choice(["df_stage", "run_date", "cfg", "batch_id"]),
        tok=rng.choice(["FROM", ")", "SELECT", ","]), cname=rng.choice(["valid_customer", "non_null_key", "positive_amount"]),
    )


def _pick_kind(rng, category):
    """plain / cascade / red_herring. See PLAN.md for what each tests."""
    r = rng.random()
    if category in CASCADES and r < 0.30:
        return "cascade"
    if r < 0.55:
        return "red_herring"
    return "plain"


def make_example(rng, category, variant_idx, kind=None):
    spec = TAXONOMY[category]
    ctx = _ctx(rng)
    kind = kind or _pick_kind(rng, category)
    error = spec["variants"][variant_idx].format(**ctx)
    first, *rest = error.split("\n")
    if len(first) > 130 and rng.random() < 0.25:  # log shipper cut the line
        first, rest = first[: rng.randint(90, 120)], []
        shown_error = first + " ...[truncated]"
    else:
        shown_error = "\n".join([first] + rest)
    evidence = first

    # Build the log as (text, gap_minutes) entries; gap None = continuation line (stack frame).
    # Timestamps are stamped at the end so they always increase.
    ev = [(d.format(**ctx), rng.randint(0, 3)) for d in rng.sample(_DISTRACTORS, rng.randint(3, 7))]

    if kind == "red_herring":
        # An error from another category that was retried and recovered, BEFORE the real failure.
        other = rng.choice([c for c in TAXONOMY if c not in (category, "UNKNOWN")])
        o_idx = rng.randrange(len(TAXONOMY[other]["variants"]) - 1)
        o_line = TAXONOMY[other]["variants"][o_idx].format(**ctx).split("\n")[0]
        at = rng.randint(0, len(ev))
        ev[at:at] = [
            (f"{rng.choice(['WARN', 'ERROR'])} {o_line} (attempt 1/3), will retry", rng.randint(0, 3)),
            (f"INFO Retry 2/3 succeeded for task {ctx['task']}", rng.randint(0, 2)),
        ]

    prefix = rng.choice(["ERROR ", "ERROR Uncaught throwable: ", "Caused by: ", ""])
    ev.append((prefix + shown_error, rng.randint(0, 3)))
    ev += [(f.format(**ctx), None) for f in rng.sample(_FRAMES, rng.randint(0, 3))]

    if kind == "cascade":
        s_cat, s_idx = rng.choice(CASCADES[category])
        symptom = TAXONOMY[s_cat]["variants"][s_idx].format(**ctx)
        ev += [(d.format(**ctx), rng.randint(1, 4)) for d in rng.sample(_DISTRACTORS, rng.randint(0, 2))]
        ev.append(("ERROR " + symptom, rng.randint(2, 30)))
        ev += [(f.format(**ctx), None) for f in rng.sample(_FRAMES, rng.randint(0, 2))]

    if category != "UNKNOWN" and rng.random() < 0.35:
        ev.append((f"ERROR Run failed with error message: Task {ctx['task']} failed. See logs for details.", 0))
    if rng.random() < 0.3:  # trailing noise after the real error
        ev.append((rng.choice(_DISTRACTORS).format(**ctx), rng.randint(0, 1)))

    minute, second, day = rng.randint(0, 1300), rng.randint(0, 20), rng.randint(1, 28)
    lines = []
    for text, gap in ev:
        if gap is None:
            lines.append(text)
            continue
        minute += gap
        second = rng.randint(second, 59) if gap == 0 else rng.randint(0, 59)
        lines.append(f"26/12/{day:02d} {(minute // 60) % 24:02d}:{minute % 60:02d}:{second:02d} {text}")

    attempts = rng.randint(1, 3)
    user = (
        f"Job: {rng.choice(_JOBS)} | Task: {ctx['task']} ({rng.choice(['notebook', 'python_wheel', 'sql', 'dlt_pipeline'])}) | Run: {rng.randint(10**11, 10**12)}\n"
        f"Cluster: {ctx['node']}, {rng.randint(1, 24)} workers, DBR {rng.choice(['14.3', '15.4', '16.4'])} LTS, {rng.choice(['spot with fallback', 'on-demand', 'spot'])}\n"
        f"Duration: {rng.randint(1, 240)} min | Attempt {attempts}/{max(attempts, rng.randint(1, 3))} | Last 5 runs: {' '.join(rng.choice('SSSF') for _ in range(5))}\n"
        f"Allowed categories: {', '.join(CATEGORIES)}\n"
        "--- log tail ---\n" + "\n".join(lines)
    )
    answer = dict(
        category=category,
        root_cause=spec["cause"].format(**ctx) + (CASCADE_NOTE if kind == "cascade" else ""),
        evidence=evidence,
        remediation=spec["fix"],
        retryable=spec["retryable"],
    )
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(answer)},
        ],
        "category": category,
        "variant": variant_idx,
        "kind": kind,
    }


def generate(n_train=3000, n_val=300, n_test=600, seed=7):
    """Balanced splits. Train/val use only 'seen' variants; half of test uses the
    held-out last variant of each category (slice='unseen')."""
    rng = random.Random(seed)

    def build(n, pick_variant, slice_name):
        rows = []
        for i in range(n):
            cat = CATEGORIES[i % len(CATEGORIES)]
            row = make_example(rng, cat, pick_variant(cat))
            row["slice"] = slice_name
            rows.append(row)
        rng.shuffle(rows)
        return rows

    seen = lambda cat: rng.randrange(len(TAXONOMY[cat]["variants"]) - 1)
    unseen = lambda cat: len(TAXONOMY[cat]["variants"]) - 1
    return {
        "train": build(n_train, seen, "seen"),
        "valid": build(n_val, seen, "seen"),
        "test": build(n_test // 2, seen, "seen") + build(n_test - n_test // 2, unseen, "unseen"),
    }


def write_jsonl(splits, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in splits.items():
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------- parsing and scoring ----------

def parse_prediction(text):
    """Model output -> dict, or None if it is not a usable JSON object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def score(rows, outputs):
    """rows: dataset rows (with gold assistant message). outputs: raw model strings."""
    assert len(rows) == len(outputs)
    n = len(rows)
    valid = cat_ok = retry_ok = grounded = 0
    tp, fp, fn = Counter(), Counter(), Counter()
    by_slice = defaultdict(lambda: [0, 0])
    for row, out in zip(rows, outputs):
        gold = json.loads(row["messages"][-1]["content"])
        log = row["messages"][1]["content"]
        pred = parse_prediction(out)
        pc = pred.get("category") if pred else None
        valid += pred is not None
        hit = pc == gold["category"]
        cat_ok += hit
        if hit:
            tp[gold["category"]] += 1
        else:
            fn[gold["category"]] += 1
            if pc in TAXONOMY:
                fp[pc] += 1
        if pred:
            retry_ok += pred.get("retryable") is gold["retryable"]
            ev = pred.get("evidence")
            grounded += isinstance(ev, str) and len(ev) > 10 and ev in log
        for key in (row.get("slice", "all"), row.get("kind")):
            if key:
                by_slice[key][0] += hit
                by_slice[key][1] += 1
    f1s = {}
    for c in CATEGORIES:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1s[c] = 2 * p * r / (p + r) if p + r else 0.0
    present = [c for c in CATEGORIES if tp[c] + fn[c]]
    metrics = {
        "n": n,
        "json_valid_rate": valid / n,
        "category_accuracy": cat_ok / n,
        "category_macro_f1": sum(f1s[c] for c in present) / max(len(present), 1),
        "retryable_accuracy": retry_ok / n,
        "evidence_grounded_rate": grounded / n,
    }
    for name, (h, t) in sorted(by_slice.items()):
        metrics[f"category_accuracy_{name}"] = h / t
    return metrics, f1s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    splits = generate(a.train, a.val, a.test, a.seed)
    write_jsonl(splits, a.out)
    print({k: len(v) for k, v in splits.items()}, "->", a.out)
