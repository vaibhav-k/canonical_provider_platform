# The Fabric app: what is built and what you set up

Synthetic records and public NPPES only. Plan:
`docs/superpowers/plans/2026-12-23-fabric-web-app.md`.

The notebooks, `sql/serving.sql`, the upload and decision checks, the job runner and
the web app in `fabric/app` are built. Notebooks `01` to `05` have run in Fabric,
including the app's first job: 9,929 records in 98 seconds with 51 model calls. The
web app was deployed on 25 December 2026.

## Checked (23 December 2026)

- The trial had 57 days left, so it ends about 18 February 2027.
- An **App** item can be created in workspace `perspecta-demo-dev`.
- `node --version` on the laptop was v24.19.0 (20 or later is needed).

## Set up the data side

1. Build the wheel (`python -m pip install build`, then `python -m build --wheel`), add
   `npi_finder-0.7.21` to the environment `npifinder-env` in place of the older wheel,
   then **Save** and **Publish** > **Publish all**.
2. Make the app's data on the laptop, then upload the folder to
   `Files/app/data` in lakehouse `demo`:

   ```powershell
   npifinder-canonical slice --registry data\nppes.csv --out data_app --providers 1000 --records 10
   ```

3. Create a SQL database named `appserving`. Open the **SQL database** item (not its
   SQL analytics endpoint, which is read-only) and run `fabric/sql/serving.sql` in a
   new query. Eight tables should appear.
   For a database made before 0.7.3, see [Upgrade to 0.7.3](#upgrade-to-073) instead.
4. Import `fabric/notebooks/05_app_job.ipynb`, attach lakehouse `demo` as its default
   and environment `npifinder-env`, and fill in `SERVER` and `DATABASE`.
5. In a query on the same SQL database, queue the first run:

   ```sql
   INSERT INTO app.job (job_id, kind) VALUES (NEWID(), 'seed');
   ```

6. Run the notebook. Then `SELECT status, message FROM app.job;` should show `done`.

## Upgrades

For a setup made with an older version. A new setup needs none of these. In every
step below, "the current wheel" is `npi_finder-0.7.21`; older wheels cannot be built
from this code.

## Upgrade to 0.7.21

Provider records can now be built on Spark, with the same tables as on one machine
for a full run. Build the wheel, replace 0.7.20 with it in `npifinder-env`, publish,
and import `fabric/notebooks/07_volume.ipynb` again. Its last cell reads the matches
of a volume run and writes the tables to `Files/volume/<records>/canonical`. Volume
records have no verified feed or feed groups. It has not run on Fabric yet.

## Upgrade to 0.7.3

In this order, so that the app never reads a table that is not there or still empty:

1. In a query on the `appserving` SQL database, run `fabric/sql/upgrade_0_7_3.sql` once.
2. Build the current wheel and publish it to `npifinder-env` (step 1 above).
3. Queue a run and run notebook `05_app_job` with the Azure OpenAI values filled in:
   `INSERT INTO app.job (job_id, kind) VALUES (NEWID(), 'refresh');`
   Use `'seed'` to run everything in `Files/app/data` again from the start; decisions
   already stored are applied by the next `'refresh'`.
4. Redeploy the app: `npx rayfin up --workspace-id <workspaceId>` in `fabric\app`.

## Upgrade to 0.7.4

The review screen now shows each candidate's rules score and the model's pick, even
when it was too doubtful to accept. The database does not change.

1. Build the current wheel and publish it to `npifinder-env` (step 1 above).
2. Queue a `'refresh'` run and run notebook `05_app_job` with the Azure OpenAI values
   filled in. Items from an earlier run show no scores until then.
3. Redeploy the app.

## Upgrade to 0.7.5

A decision that was undone and then made again left the location marked historical,
so search did not show it. The database and the app do not change.

1. Build the current wheel and publish it to `npifinder-env` (step 1 above).
2. For a provider already stuck this way, open the app, **Undo** the decision, wait
   for the run to finish, then make the decision again.

## Upgrade to 0.7.6

Before replacing a record, the upload screen now shows every value that would change,
not only name, address and date. In this order:

1. In a query on the `appserving` SQL database, run `fabric/sql/upgrade_0_7_6.sql` once.
2. Build the current wheel and publish it to `npifinder-env` (step 1 above).
3. Queue a `'refresh'` run and run notebook `05_app_job`. Until then the screen
   compares only the values it did before.
4. Redeploy the app.

## Upgrade to 0.7.7

Matching changed; the tables and the app did not. Build the current wheel, publish it
to `npifinder-env` in place of the older one, and run notebooks 02 and 03 again, or upload a
file in the app.

- A surname with no first name or initial is no longer read as a moved provider, and
  is not matched by the rules to a different surname.
- Two NPPES entries with the same name, street and phone that tie take the NPI the
  provider's other records carry; otherwise a person decides.
- `evaluation.json` has a new figure, `wrong_npi`: records given another provider's
  NPI.

## Upgrade to 0.7.8

What is labelled historical changed; the tables and the app did not. Build the current
wheel and publish it to `npifinder-env`. Then start a new run: an update keeps the
cut-off saved with the last run and rebuilds only the providers that changed.

- Notebooks: rename `Files/demo/run`, then run notebooks 02 and 03.
- App: queue a `seed` job and run notebook 05. Records uploaded earlier are not in
  the new run.

- A value is historical below a confidence of 0.3, not 0.4, so some addresses that one
  source reports are now listed.
- An address with a confidence below 0.4 is listed with none of its values marked
  active.

## Upgrade to 0.7.9

Matching changed; the tables and the app did not. Build the current wheel and publish it
to `npifinder-env`. Then start a new run, as for 0.7.8 above: an update keeps earlier
matches.

The rules no longer accept these on score alone; the model or a person looks first:

- A first name that differs from the NPPES entry. A nickname, an initial or a typo
  does not count as different. A typo is two swapped neighbouring letters, or one
  wrong, missing or extra letter inside a name that no NPPES provider has.
- A house number that differs on the same road with much the same phone.
- A record with no first name, unless its phone or its street matches.

"Emma" is no longer read as a nickname of "Emily". Expect more model calls than with
0.7.8, and possibly more records in the review queue.

## Upgrade to 0.7.10

Records in review that share a name, address and phone now show on one card, and as a
new provider they get one provider ID. Build the current wheel, publish it to
`npifinder-env`, then redeploy the app. Do both before deciding such a card. No new run
or table change is needed.

## Upgrade to 0.7.12

Adds matching on Spark, not yet used by the app or the other notebooks. To check it,
publish the current wheel to `npifinder-env`, import `06_spark_match` and run it. It
passes when `differing` is 0, and it reports the seconds of each stage.
It is built for Spark 4.1 (Fabric runtime 2.0), matches
a fresh run only and does not call Azure OpenAI. The app needs no redeploy.

## Upgrade to 0.7.13

Adds a speed test at volume. Publish the current wheel to `npifinder-env`, import
`07_volume` and run it. It makes synthetic records from the demo registry, matches
them on Spark and reports the seconds of each stage. It writes under `Files/volume`.
The registry must hold one active provider for each 30 records.

## Upgrade to 0.7.14

Matching on Spark splits each state into tasks of about 1,000 records and gives each
task only the reference rows its records can reach. The results do not change. Publish
the current wheel to `npifinder-env` and run `06_spark_match` or `07_volume` again.
`largest_task_reference_rows` replaces `largest_state_reference_rows`.

## Upgrade to 0.7.15

Matching looks a record up in the pool of records with a usable NPI on the narrow keys
first, and on every key only when that leaves it unclear. A large run compares far
fewer rows. A record that is clear on the narrow keys is not compared with rivals that
only the broad keys would find, so a score can differ slightly. Publish the current
wheel to `npifinder-env`, run `06_spark_match`, then `07_volume`.

## Upgrade to 0.7.16

Records without a usable NPI that read the same on every compared field are scored
once, and each gets that result. With Azure OpenAI on, they cost one model call.
Spark splits the work into tasks after this, so there can be fewer tasks.
`distinct_records` in the timings is how many were scored. Publish the current wheel
to `npifinder-env`, run `06_spark_match`, then `07_volume`.

## Upgrade to 0.7.17

Spark keeps one row, with a count, for pool records of one provider that read the
same, and releases the tables it stored once the result is stored. Results do not
change. `valid_records` and `pool_rows` in the timings show the rows before and after.
Publish the current wheel to `npifinder-env`, run `06_spark_match`, then `07_volume`.

## Upgrade to 0.7.18

`07_volume` can make 250 million records. It needs a registry of the whole country,
because the three states give about 21 million at most.

1. Download the full monthly NPPES zip from
   <https://download.cms.gov/nppes/NPI_Files.html>.
2. Build the registry, without `--states`:

   ```powershell
   npifinder-data nppes <download>.zip data\registry_us.csv --taxonomy-map reference\nucc_taxonomy_26_1.csv
   ```

3. Upload `data\registry_us.csv` to `Files/volume/registry_us.csv` in the demo
   lakehouse, publish the current wheel to `npifinder-env` and import `07_volume`.
4. Run up to the cell that saves the records. Each provider gets 36 records, so
   250 million needs about 6.9 million active providers. If the file holds fewer, the
   run stops and says how many there are; raise `PER_PROVIDER` to 40.

Matching has not run on 250 million records.

## Upgrade to 0.7.20

Matching now stores only the row numbers of each task's reference rows, not a copy of
the rows. Records without a well-formed NPI are spread over tasks instead of all
landing in one, and the registry is spread over tasks after it is read. The results do
not change. Publish the current wheel to `npifinder-env`, run `06_spark_match`, then
`07_volume`. Compare `spark_seconds` with the run before: the stored tables are
smaller, but the rows are now joined while scoring.

## Upgrade to 0.7.19

Matching no longer copies the registry, or the NPIs that records hold, to the driver.
A state with a task over `max_reference_rows` is split into more tasks instead of
stopping the run. The results do not change. Publish the current wheel to
`npifinder-env`, run `06_spark_match`, then `07_volume`. The timings no longer have
`registry_to_driver_seconds`.

One limit remains: matching stops near its end if more than `max_loose` (500,000)
records cannot be placed.

## Deploy the web app

Do this after the first run shows `done`.

1. In `fabric/app/rayfin/rayfin.yml`, under `connectors`, set `workspaceId` and `itemId`
   to the IDs in the address of the `appserving` database.
2. In `fabric/app/rayfin/functions/src/function_app.ts`, set `WORKSPACE_ID` and
   `NOTEBOOK_ID` to the IDs in the address of notebook `05_app_job`.
3. Deploy:

   ```powershell
   cd fabric\app
   npm install
   npm install --prefix rayfin\functions
   npx rayfin login
   npx rayfin up --workspace-id <workspaceId>
   ```

4. Open the app from the workspace. Search, open one provider, decide one review item
   and upload the template file.

   - **Search** takes a name, NPI, specialty, city, state or ZIP, lists one row per
     provider and opens the details beside the list on a wide screen.
   - **Upload** lists the rows that reuse a record ID, and waits for a tick before it
     replaces those records.
   - **Review** puts the newest uploads first, shows the record beside each candidate
     and asks you to confirm. Every waiting record is a card that opens when
     clicked, the list has a filter, and **Apply** stays in view. **Undo**,
     under Decisions made, deletes a decision and runs again. Any app user can undo any
     user's decision; earlier runs keep the decisions they applied in
     `app_decisions.csv`.
5. Another user also needs access to the app and the database, and the role:
   `ALTER ROLE app_user ADD MEMBER [someone@your.tenant];`
   `app_user` can do everything in the app. For separate viewer, reviewer and uploader
   roles, run `sql/upgrade_roles.sql` once and use those instead.

To test the app's logic without Fabric: `npm test` in `fabric/app`.

## When a job fails

- Its row in `app.job` holds the message. The app keeps showing the last good results.
- `Msg 46519 ... DML Operations are not supported`: the query ran on the SQL analytics
  endpoint. Run it on the SQL database item.
- `No job was waiting`: queue a job first (step 5 above, with `'refresh'` after the
  first run).
- A job stuck in `queued` or `running`:
  `UPDATE app.job SET status = 'failed' WHERE status IN ('queued', 'running');`
- A review item marked as refused: choose **Undo** on it under Decisions made, then
  decide again.
- An upload that makes every job fail:
  `UPDATE app.upload SET job_id = 'skipped' WHERE upload_id = '<id>';`
