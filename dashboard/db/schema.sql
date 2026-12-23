-- LiveBetter unified study schema (v2) — extends the legacy TSV voting schema.
-- Apply: mysql -u root livebetter < db/schema.sql
-- Safe to re-run (uses IF NOT EXISTS where supported).

-- Accounts: study participants + facility managers + admins.
-- Access is via a high-entropy participant code stored as SHA-256 hash.
CREATE TABLE IF NOT EXISTS accounts (
  id              INT AUTO_INCREMENT PRIMARY KEY,
  username        VARCHAR(64)  NOT NULL,
  display_name    VARCHAR(128) NOT NULL,
  bc_id           INT          NOT NULL,
  participant_no  TINYINT      NULL COMMENT 'BC1 study participant number 1-15',
  code_hash       CHAR(64)     NOT NULL COMMENT 'SHA-256 hex of access code',
  password_hash   VARCHAR(255) NULL COMMENT 'scrypt salt:hash for username+password login',
  active          TINYINT(1)   NOT NULL DEFAULT 1,
  created_at      TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_accounts_username (username),
  UNIQUE KEY uq_accounts_code_hash (code_hash),
  KEY idx_accounts_bc (bc_id),
  CONSTRAINT fk_accounts_bc FOREIGN KEY (bc_id) REFERENCES business_cases (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Many-to-many roles per account: 'occupant' | 'facility_manager' | 'admin'
CREATE TABLE IF NOT EXISTS account_roles (
  account_id  INT NOT NULL,
  role        ENUM('occupant','facility_manager','admin') NOT NULL,
  PRIMARY KEY (account_id, role),
  CONSTRAINT fk_roles_account FOREIGN KEY (account_id)
    REFERENCES accounts (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Rooms each account may act as occupant in (BC4: several rooms per account).
CREATE TABLE IF NOT EXISTS account_rooms (
  account_id  INT NOT NULL,
  room_id     INT NOT NULL,
  PRIMARY KEY (account_id, room_id),
  CONSTRAINT fk_acct_rooms_account FOREIGN KEY (account_id)
    REFERENCES accounts (id) ON DELETE CASCADE,
  CONSTRAINT fk_acct_rooms_room FOREIGN KEY (room_id)
    REFERENCES rooms (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Sensor devices mapped to rooms (room_id NULL = not yet assigned).
CREATE TABLE IF NOT EXISTS devices (
  id          INT AUTO_INCREMENT PRIMARY KEY,
  site_key    VARCHAR(128) NOT NULL COMMENT 'collector site key, e.g. bc1/Marketing',
  bc_id       INT          NOT NULL,
  room_id     INT          NULL,
  label       VARCHAR(128) NULL,
  UNIQUE KEY uq_devices_site_key (site_key),
  KEY idx_devices_room (room_id),
  CONSTRAINT fk_devices_bc FOREIGN KEY (bc_id) REFERENCES business_cases (id),
  CONSTRAINT fk_devices_room FOREIGN KEY (room_id)
    REFERENCES rooms (id) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Extend legacy votes table for account-linked votes + mandatory comment.
ALTER TABLE votes
  ADD COLUMN IF NOT EXISTS account_id INT NULL AFTER room,
  ADD COLUMN IF NOT EXISTS room_id   INT NULL AFTER account_id,
  ADD COLUMN IF NOT EXISTS comment   TEXT NOT NULL DEFAULT '' AFTER general,
  ADD COLUMN IF NOT EXISTS legacy    TINYINT(1) NOT NULL DEFAULT 0 AFTER comment;

ALTER TABLE votes
  ADD INDEX IF NOT EXISTS idx_votes_account (account_id),
  ADD INDEX IF NOT EXISTS idx_votes_room_id (room_id);

-- Rows imported from the legacy TSV platform have no account link.
UPDATE votes SET legacy = 1 WHERE account_id IS NULL;

-- votes.account_id intentionally has no FK: legacy/migrated rows keep NULL,
-- and votes must survive account deletion for study integrity.

-- Simple key-value settings store (e.g. global voting pause).
CREATE TABLE IF NOT EXISTS settings (
  `key`      VARCHAR(64)  PRIMARY KEY,
  `value`    VARCHAR(255) NOT NULL,
  updated_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Voting is open unless an admin pauses it from the /vote page.
INSERT INTO settings (`key`, `value`) VALUES ('voting_enabled', '1')
ON DUPLICATE KEY UPDATE `key` = `key`;

-- Disclosed user-behaviour tracking (participant guide): logins, page
-- views with time-on-page, and vote submissions.
CREATE TABLE IF NOT EXISTS user_events (
  id          BIGINT AUTO_INCREMENT PRIMARY KEY,
  account_id  INT          NOT NULL,
  event_type  ENUM('login','page_view','click','vote_submit') NOT NULL,
  page        VARCHAR(255) NULL,
  duration_ms INT          NULL,
  metadata    JSON         NULL,
  created_at  TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  KEY idx_user_events_account (account_id),
  KEY idx_user_events_type (event_type),
  CONSTRAINT fk_events_account FOREIGN KEY (account_id)
    REFERENCES accounts (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Monthly energy readings (manual upload until the automatic energy
-- pipeline lands). One row per BC / month / meter label.
CREATE TABLE IF NOT EXISTS energy_readings (
  id           INT AUTO_INCREMENT PRIMARY KEY,
  bc_id        INT          NOT NULL,
  month        CHAR(7)      NOT NULL COMMENT 'YYYY-MM',
  site_label   VARCHAR(128) NOT NULL COMMENT 'meter/building label, e.g. Building A',
  kwh          DECIMAL(12,3) NOT NULL,
  source       VARCHAR(64)  NOT NULL DEFAULT 'manual',
  uploaded_by  VARCHAR(64)  NOT NULL,
  created_at   TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at   TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  UNIQUE KEY uq_energy_reading (bc_id, month, site_label),
  KEY idx_energy_bc_month (bc_id, month),
  CONSTRAINT fk_energy_bc FOREIGN KEY (bc_id)
    REFERENCES business_cases (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Data-resilience alerts (e.g. sensor_stale when a site stops reporting).
-- Opened/resolved lazily by /api/alerts; acknowledged from the dashboard.
CREATE TABLE IF NOT EXISTS alerts (
  id          INT AUTO_INCREMENT PRIMARY KEY,
  alert_type  VARCHAR(64)  NOT NULL COMMENT 'e.g. sensor_stale',
  severity    ENUM('info','warning','critical') NOT NULL DEFAULT 'warning',
  site        VARCHAR(128) NOT NULL COMMENT 'collector site key, e.g. bc1/Marketing',
  message     VARCHAR(500) NOT NULL,
  status      ENUM('open','acknowledged','resolved') NOT NULL DEFAULT 'open',
  created_at  TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  resolved_at TIMESTAMP    NULL,
  KEY idx_alerts_status (status),
  KEY idx_alerts_site (site)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
