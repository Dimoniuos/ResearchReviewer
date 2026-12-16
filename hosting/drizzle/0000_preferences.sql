CREATE TABLE preferences (
  user_id TEXT NOT NULL,
  browser_id TEXT NOT NULL,
  language TEXT NOT NULL CHECK (language IN ('auto', 'ru', 'en')),
  detail TEXT NOT NULL CHECK (detail IN ('short', 'detailed')),
  PRIMARY KEY (user_id, browser_id)
);
