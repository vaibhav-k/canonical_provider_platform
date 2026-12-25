-- Optional: separate viewer, reviewer and uploader roles. Run once in the query
-- editor of "appserving". The database enforces them, since the app signs in as the
-- person using it. Workspace admins and database owners can still do everything.
CREATE ROLE app_viewer;
CREATE ROLE app_reviewer;
CREATE ROLE app_uploader;
GO

GRANT SELECT ON SCHEMA::app TO app_viewer;

GRANT SELECT ON SCHEMA::app TO app_reviewer;
GRANT INSERT, DELETE ON app.decision TO app_reviewer;
GRANT INSERT ON app.job TO app_reviewer;

GRANT SELECT ON SCHEMA::app TO app_uploader;
GRANT INSERT ON app.upload TO app_uploader;
GRANT INSERT ON app.upload_row TO app_uploader;
GRANT INSERT ON app.job TO app_uploader;
GO

-- Put each person in one or more roles, and take them out of app_user (full access):
-- ALTER ROLE app_reviewer ADD MEMBER [someone@your.tenant];
-- ALTER ROLE app_user DROP MEMBER [someone@your.tenant];
