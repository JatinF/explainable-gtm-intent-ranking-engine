# Data generation

`generate` uses integer mixing with seed 17. It does not call NumPy's random generator. The full profile is 5,000 accounts, 100 events each, 5 contacts, 20 intent rows, 3 opportunities, and 2 notes. Accounts whose index is divisible by 100 belong to `SYN-TENANT-SOUTHBEND` and are left out of the model matrix.

Qualifying meetings are placed in three bands so the train, validation, and test label windows can each contain both classes. A meeting on a day after `as_of` can affect the label and cannot affect that row's features.

The benchmark JSON records the profile that actually ran. Design counts and measured counts are the same only when `profile` is `full`.
