-- Migration 002 — alerts table (stale-sensor detection and future data alerts).
-- Apply on the server: mysql -u root livebetter < db/migrations/002_alerts.sql
-- Safe to re-run (IF NOT EXISTS throughout).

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
