# Search outage, 21 May 2026

## What happened
Search returned errors for 47 minutes. A config change set the connection pool to 5 instead of 50, and requests queued until they timed out.

## Why it took so long
The alert went to a channel nobody watches at weekends. The change was also not in the release notes, so nobody suspected it.

## Fixes
Pool size now has a lower limit in code. Alerts page the person on call.
