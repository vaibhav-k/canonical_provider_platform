-- The app's database (Fabric SQL database "appserving"). Run once in its query editor.
-- Synthetic records and public NPPES only.
CREATE SCHEMA app;
GO

CREATE TABLE app.provider_site (
    provider_id NVARCHAR(40) NOT NULL,
    npi NVARCHAR(10) NOT NULL,
    name NVARCHAR(400) NOT NULL,
    specialty NVARCHAR(2000) NOT NULL,
    address NVARCHAR(400) NOT NULL,
    city NVARCHAR(200) NOT NULL,
    state NVARCHAR(50) NOT NULL,
    zip NVARCHAR(20) NOT NULL,
    phone NVARCHAR(200) NOT NULL,
    accepting_new_patients NVARCHAR(50) NOT NULL,
    location_id NVARCHAR(40) NOT NULL,
    PRIMARY KEY (provider_id, location_id)
);

CREATE TABLE app.fact (
    provider_id NVARCHAR(40) NOT NULL,
    fact_no INT NOT NULL,
    site NVARCHAR(1000) NOT NULL,
    field NVARCHAR(50) NOT NULL,
    value NVARCHAR(1000) NOT NULL,
    source_system NVARCHAR(200) NOT NULL,
    source_date NVARCHAR(10) NOT NULL,
    confidence NVARCHAR(20) NOT NULL,
    band NVARCHAR(20) NOT NULL,
    PRIMARY KEY (provider_id, fact_no)
);

CREATE TABLE app.review_item (
    item_id NVARCHAR(100) NOT NULL,
    npi NVARCHAR(10) NOT NULL DEFAULT '',
    name NVARCHAR(700) NOT NULL,
    address NVARCHAR(400) NOT NULL,
    city NVARCHAR(200) NOT NULL,
    state NVARCHAR(50) NOT NULL,
    phone NVARCHAR(200) NOT NULL,
    specialty NVARCHAR(400) NOT NULL,
    source_system NVARCHAR(200) NOT NULL,
    reason NVARCHAR(2000) NOT NULL,
    candidates NVARCHAR(MAX) NOT NULL,
    PRIMARY KEY (item_id)
);

CREATE TABLE app.source_record (
    record_id NVARCHAR(100) NOT NULL,
    name NVARCHAR(700) NOT NULL,
    address NVARCHAR(400) NOT NULL,
    city NVARCHAR(200) NOT NULL,
    state NVARCHAR(50) NOT NULL,
    source_system NVARCHAR(200) NOT NULL,
    source_date NVARCHAR(10) NOT NULL,
    details NVARCHAR(MAX) NOT NULL DEFAULT '',
    PRIMARY KEY (record_id)
);

CREATE TABLE app.decision (
    item_id NVARCHAR(100) NOT NULL,
    kind NVARCHAR(10) NOT NULL DEFAULT 'match',
    decision NVARCHAR(20) NOT NULL,
    chosen_id NVARCHAR(10) NOT NULL DEFAULT '',
    note NVARCHAR(400) NOT NULL DEFAULT '',
    reviewer NVARCHAR(200) NOT NULL DEFAULT SUSER_SNAME(),
    decided_at DATETIME2(0) NOT NULL DEFAULT SYSUTCDATETIME(),
    error NVARCHAR(400) NULL,
    PRIMARY KEY (item_id)
);

CREATE TABLE app.upload (
    upload_id NVARCHAR(36) NOT NULL,
    file_name NVARCHAR(260) NOT NULL,
    row_count INT NOT NULL CHECK (row_count BETWEEN 1 AND 1000),
    created_by NVARCHAR(200) NOT NULL DEFAULT SUSER_SNAME(),
    created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    job_id NVARCHAR(36) NULL,
    PRIMARY KEY (upload_id)
);

CREATE TABLE app.upload_row (
    upload_id NVARCHAR(36) NOT NULL,
    row_no INT NOT NULL,
    payload NVARCHAR(4000) NOT NULL,
    error NVARCHAR(400) NULL,
    PRIMARY KEY (upload_id, row_no)
);

CREATE TABLE app.job (
    job_id NVARCHAR(36) NOT NULL,
    kind NVARCHAR(10) NOT NULL CHECK (kind IN ('seed', 'refresh')),
    status NVARCHAR(10) NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'running', 'done', 'failed')),
    message NVARCHAR(400) NOT NULL DEFAULT '',
    created_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    finished_at DATETIME2 NULL,
    gate INT NOT NULL DEFAULT 1 CHECK (gate = 1),
    PRIMARY KEY (job_id)
);
GO

-- Only one job may be waiting or running.
CREATE UNIQUE INDEX one_open_job ON app.job (gate)
    WHERE status IN ('queued', 'running');
GO

-- Give app users this role: ALTER ROLE app_user ADD MEMBER [someone@your.tenant];
CREATE ROLE app_user;
GRANT SELECT ON SCHEMA::app TO app_user;
GRANT INSERT, DELETE ON app.decision TO app_user;
GRANT INSERT ON app.upload TO app_user;
GRANT INSERT ON app.upload_row TO app_user;
GRANT INSERT ON app.job TO app_user;
