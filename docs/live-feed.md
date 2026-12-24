# Live NFL game state feeds

Research only, checked December 24, 2026. No accounts were created, no terms were accepted through signup or checkout, and nothing was purchased. Only ESPN's anonymous scoreboard was sampled; authenticated feeds were assessed from public documentation. A published refresh interval or cache lifetime is not a measurement of how late data arrives after a snap.

## Comparison

| Feed | Live fields and gaps | Refresh or delay | Rate limits and cost (USD) | Personal use | Breakage risk (assessment) |
| --- | --- | --- | --- | --- | --- |
| [ESPN scoreboard](https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard) | Score, clock, quarter observed. Possession, down/distance, field position and both timeout counts reported in the in-game `situation`; live values and completeness **unconfirmed**. | Refresh interval and end-to-end delay **unconfirmed**. | Responded without a key or charge; no documented plan or rate limit (**unconfirmed**). | Disney's general terms permit limited personal viewing, not scripted access without express written permission. | **High:** undocumented; neither schema nor availability is promised. |
| [API-Sports API-NFL](https://api-sports.io/documentation/nfl/v1) | Score and quarter; schema has `game.status.timer`, but live clock availability/semantics **unconfirmed**. Possession, current down/distance, field position and timeouts are not in the published game/scoring-event schemas. | `/games` and `/games/events` documented at 30 s refresh; end-to-end delay **unconfirmed**. | Free: 100/day, 10/min. Pro: $15/mo, 7,500/day, 300/min. | Terms allow project use, but grant no data publication license; any third-party rights needed for this private use are **unconfirmed**. | **Medium:** documented v1; compatibility guarantees and SLA **unconfirmed**. |
| [Sportradar NFL v7 Game Boxscore](https://developer.sportradar.com/football/reference/nfl-game-boxscore) | Documents all eight requested live inputs together: score, clock, quarter, possession, down, distance, field position and timeouts. No canonical nflverse `play_id`; live fill rates **unconfirmed**. | Vendor says real time; 3 s in-progress cache TTL; end-to-end delay **unconfirmed**. | $0 for 30-day evaluation; default 1 req/s and 1,000 calls per rolling 30 days. Production limits are contractual; price **unconfirmed**. | Trial is for internal noncommercial evaluation only, not ongoing hobby use. Production personal-use availability **unconfirmed**. | **Lower schema risk:** published version support and change log; trial expires and continuing access depends on a contract. |
| [TheRundown V2 Events](https://docs.therundown.io/reference/live-game-state) | Ultra and above document all eight inputs via `score` and `live_game_state.football`. Inapplicable/unavailable fields may be omitted; numeric yard-line orientation **unconfirmed**. No canonical nflverse `play_id`. | Vendor NFL WebSocket scores: 19 s median, 33 s p95 across nine games; REST and exact full-state delay **unconfirmed**. | Free: $0, 1 req/s, 20k points/day (200k/mo), **no full live state**. Ultra: $599/mo, 10 req/s, 500M points/mo. | Terms explicitly permit internal personal use on the subscribed tier. Raw response publication is not granted by a standard plan. | **Medium:** documented V2 and stable IDs, but the necessary state depends on paid entitlement; long-term schema and uptime guarantees **unconfirmed**. |

## Evidence by feed

### ESPN

- Anonymous responses checked: the [default scoreboard](https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard) returned 16 pregame events and the [December 20 slate](https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?dates=20261220) returned 12 completed events. `events[].id`, `status.period`, `status.clock`/`status.displayClock`, and `competitions[].competitors[]` with `homeAway` and `score` were present. Neither snapshot included `competitions[].situation`; this verifies the envelope, not live availability or latency.
- A [community scoreboard integration](https://community.home-assistant.io/t/nfl-game-sensor-scores-possession-etc/81314?page=5) shows `situation.possession`, `downDistanceText`, `homeTimeouts` and `awayTimeouts`. A [separate integration](https://github.com/ohmybahgosh/TiviBro/commit/ad602e3d8cbd8b6285e5cc9db305c2edb0608a9f) uses `situation.yardLine` and `distance` and reports a home-goal-line coordinate; this is not an ESPN contract. Numeric down and field orientation weren't verified on a live response.
- Join the scoreboard's event ID to the [nflverse schedules `espn` column](https://nflverse.github.io/dictionary/#schedules), normalizing both as ID strings. Despite the easy join, do not select it for polling: [Disney Terms of Use §2](https://disneytermsofuse.com/english/) covers ESPN-branded products, restricts reproduction/redistribution and expressly bars scripted access without permission. A separate license for this endpoint is **unconfirmed**.

### API-Sports

- The [NFL v1 reference](https://api-sports.io/documentation/nfl/v1) documents `/games?live=all`, `scores.home.total` and `scores.away.total`, and `game.status.short` values `Q1`–`Q4`, `HT`, `OT`, etc. `/games/events` shows timestamped **scoring** events, not the current situation between snaps. Do not substitute its last scoring team or event clock for current possession or clock.
- The [vendor's NFL plan guide](https://www.api-football.com/news/post/how-to-get-started-with-api-nfl-the-complete-beginners-guide) lists both burst and daily caps; with a single request every 30 seconds, the free quota lasts just 50 minutes. The [terms](https://api-sports.io/terms) describe individual accounts and using data to build apps, prohibit direct resale, and make users responsible for any rights required to use or publish partner data. Cheap for scores, not enough for this predictor.

### Sportradar

- The [Game Boxscore reference](https://developer.sportradar.com/football/reference/nfl-game-boxscore) and [live integration guide](https://developer.sportradar.com/football/docs/nfl-ig-live-game-retrieval) describe a single response with the current situation separate from the last event. No play-by-play call is required for the proposed mapping.
- The [trial and account documentation](https://developer.sportradar.com/getting-started/docs/your-account) says trial data generally has the same freshness as production; check the actual NFL quota before relying on the default. One three-hour game at 15-second polling uses about 720 calls before schedule lookup and retries. The default trial is therefore useful for a one-game evaluation, not for a season. See the [NFL product listing](https://marketplace.sportradar.com/products/64d179bb0a92ec119620d9d5), [version policy](https://developer.sportradar.com/getting-started/docs/versioning), and [NFL change log](https://developer.sportradar.com/football/reference/nfl-change-log).
- The [master terms §§1.14 and 3](https://developer.sportradar.com/sportradar-updates/page/terms-and-conditions) limit trial access to internal evaluation and exclude uses involving publication or display of the data. **No raw response is saved in this repository.** The provider's live integration guide has a published Boxscore header example; a reusable raw fixture would need permission.

### TheRundown

- The [event schema](https://docs.therundown.io/reference/data-model) gives scores and status; the [live state reference](https://docs.therundown.io/reference/live-game-state) gives `period`, `clock_seconds` and `football` possession team ID, down, distance, yard line and both timeout counts. For WebSocket delivery, only the `live` channel carries full state; the `scores` channel strips it. Finished events can keep their last state, so check the score status independently.
- The [pricing](https://therundown.io/pricing/api) and [quota docs](https://docs.therundown.io/rate-limits) distinguish calls from billable data points: a returned event with live state costs an extra point. The provider's [latency report](https://docs.therundown.io/reference/latency-and-freshness) measures WebSocket scores and plays separately; the scores figures in the table are not a promise for the entire state. [Terms §3](https://therundown.io/terms-and-privacy) permits internal personal use and paid-plan modeling, with restrictions on retention, redistribution and exposing raw responses.

## Recommendation

**Use Sportradar NFL v7 Game Boxscore for a one-game internal evaluation, if the owner later chooses to authorize a trial and the trial terms cover the intended test.** It documents every required live input in one response, including both timeout counts and the territory needed to normalize ball position. Before choosing a production feed, verify accepted pre-snap states, timeout resets, possession changes, review reversals and venue-to-feed delay during an actual game, and confirm ongoing personal-use rights and price. TheRundown Ultra is a documented ongoing personal-use option if its price is acceptable, not a low-cost fallback. None of the options reviewed is confirmed to provide complete ongoing live state at a low personal-use price; if ongoing access cannot be justified, keep replay mode rather than filling missing fields or silently switching to ESPN.

## Sportradar → `GameState`

Use [Weekly Schedule](https://developer.sportradar.com/football/reference/nfl-weekly-schedule) to find the Sportradar game UUID for a unique [nflverse schedule](https://nflverse.github.io/dictionary/#schedules) row: check season/phase, designated home and away teams after abbreviation normalization, and scheduled kickoff converted to the same time zone. Keep the verified crosswalk by UUID; do not assume the providers number postseason weeks identically or use the same IDs. Exclude preseason. Take pregame lines from a schedule snapshot pinned before kickoff. Paths below are for the Game Boxscore JSON unless identified as schedule data.

| `GameState` field | Type | Source and conversion |
| --- | --- | --- |
| `game_id` | `str` | Matched nflverse `game_id`, not the Sportradar UUID. |
| `play_id` | `int` | Assign a local game-scoped increasing snapshot ID to each distinct accepted state; an unchanged poll keeps its ID. The provider's `last_event.play.id`, when present, is a GUID for the preceding event, not nflverse's ID for the upcoming snap. Keep it as provenance outside `GameState`; do not wait for it to change before accepting a correction. |
| `season` | `int` | nflverse `season` (not the calendar year of a January game). |
| `week` | `int` | nflverse `week`. |
| `home_team` | `str` | nflverse `home_team`; match to `summary.home` by the verified team crosswalk. |
| `away_team` | `str` | nflverse `away_team`; match to `summary.away` by the verified team crosswalk. |
| `quarter` | `int` | Root `quarter`; accept regulation periods 1–4 only. |
| `seconds_remaining` | `float` | Parse root `clock` (`MM:SS`) to seconds within the quarter; add `(4 - quarter) × 900` for remaining regulation seconds. Do not use the last event's clock or extrapolate from wall time. |
| `home_score` | `int` | `summary.home.points`, current cumulative score. |
| `away_score` | `int` | `summary.away.points`, current cumulative score. |
| `posteam` | `str` | `situation.possession.id` matched to `summary.home.id` or `summary.away.id`; emit the corresponding nflverse team abbreviation. |
| `down` | `int` | `situation.down`; require 1–4. No down means no eligible pre-snap state. |
| `ydstogo` | `int` | `situation.yfd`, current yards to gain. Don't infer it from the previous play or a display string. |
| `yardline_100` | `int` | `situation.location.yardline` is measured from the goal line of `situation.location.id`'s team. If that team has possession, use `100 - yardline`; if it's the defending team, use `yardline` (either gives 50 at midfield). Reject unresolved territory off midfield. |
| `home_timeouts` | `int` | `summary.home.remaining_timeouts`, current remaining count (0–3 in regulation). |
| `away_timeouts` | `int` | `summary.away.remaining_timeouts`, current remaining count (0–3 in regulation). |
| `spread_line` | `float` | Pregame nflverse `spread_line`; positive means home favored, per the spec. |
| `total_line` | `float` | Pregame nflverse `total_line`. |
| `neutral_site` | `bool` | nflverse `location == "Neutral"`, as in replay. |
| `home_rest` | `int` | nflverse `home_rest` in days. |
| `away_rest` | `int` | nflverse `away_rest` in days. |
| `postseason` | `bool` | nflverse `game_type != "REG"` after excluding preseason, as in replay. |

Accept only a valid regulation pre-snap situation in an `inprogress` snapshot. Read all live inputs from the same response. The state after a completed play can describe the situation **before the next snap**; it must never be backdated to predict the completed play. Don't emit new predictions at halftime, in overtime, after the final, or during a non-scrimmage/invalid state without an eligible down and possession. Missing values (including pregame inputs) and inconsistent clocks, teams or field positions must not become zeros or be patched with fields from an older snapshot. Whether provider snapshots are consistently complete and aligned at transitions remains **unconfirmed** until the live evaluation.
