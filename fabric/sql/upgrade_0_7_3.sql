-- For an "appserving" database made before 0.7.3. Run once in its query editor,
-- then publish the 0.7.3 wheel, run a job, and deploy the app.
-- A new database needs only serving.sql.
ALTER TABLE app.review_item ADD npi NVARCHAR(10) NOT NULL DEFAULT '';
GO

CREATE TABLE app.source_record (
    record_id NVARCHAR(100) NOT NULL,
    name NVARCHAR(700) NOT NULL,
    address NVARCHAR(400) NOT NULL,
    city NVARCHAR(200) NOT NULL,
    state NVARCHAR(50) NOT NULL,
    source_system NVARCHAR(200) NOT NULL,
    source_date NVARCHAR(10) NOT NULL,
    PRIMARY KEY (record_id)
);
GO

-- Lets a reviewer undo a decision.
GRANT DELETE ON app.decision TO app_user;
