# Feature contract

Profile fields are industry, region, segment, and employee count, encoded as indicators plus the count.

Behavior fields use only rows with `day <= as_of`:

| Feature | Window |
| --- | --- |
| website_visits_7d, 30d, 90d | page and pricing views |
| pricing_page_visits_14d | pricing kind |
| email_events_30d | email kind |
| intent_signal_7d, 30d | mean intensity |
| intent_topic_diversity_30d | distinct topics |
| active_contacts_30d | contacts seen in the window |
| decision_maker_contacts_30d | champion or economic buyer |
| meetings_before | qualifying meetings on or before as_of |
| open_opportunity | opened on or before as_of and not yet closed |
| past_win | opportunity outcome on or before as_of |
| stage_before | stage implied by days since open, capped at 3 |
| engagement_growth_30d | change versus the previous 30 days |
| last_activity_days_ago | age of the latest visible event, or 999 |
| stale_signal | age greater than 21 days |
| missing_intent | no intent row in 30 days |

`label` is excluded. `latent` is excluded. A leakage test rebuilds one snapshot after future rows are removed and compares every feature column.
