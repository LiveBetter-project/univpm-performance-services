-- Migration 001 — settings (voting pause) + user_events (behaviour tracking).
-- Apply on the server: mysql -u root livebetter < db/migrations/001_settings_and_user_events.sql
-- Safe to re-run (IF NOT EXISTS throughout).

CREATE TABLE IF NOT EXISTS settings (
  `key`      VARCHAR(64)  PRIMARY KEY,
  `value`    VARCHAR(255) NOT NULL,
  updated_at TIMESTAMP    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

INSERT INTO settings (`key`, `value`) VALUES ('voting_enabled', '1')
ON DUPLICATE KEY UPDATE `key` = `key`;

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
