-- For an "appserving" database made before 0.7.6. Run once in its query editor,
-- then publish the 0.7.6 wheel, run a job, and deploy the app.
-- A new database needs only serving.sql.
ALTER TABLE app.source_record ADD details NVARCHAR(MAX) NOT NULL DEFAULT '';
