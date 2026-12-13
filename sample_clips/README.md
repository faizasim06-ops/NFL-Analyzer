# Sample clips

Clips are **not** committed (they are git-ignored). Put your own here, from
sources you are allowed to use. Short clips (5 to 30 seconds) work best.

A useful test set covers the variation the tool must handle:

| Kind | Why | Example source |
| --- | --- | --- |
| Wide All-22 / end zone, one full play | Main analysis target | NFL 1st and Future / Health and Safety Kaggle competition videos (Endzone and Sideline views) |
| Broadcast with a replay, score bug and camera cuts | Cut detection, replay detection, graphics mask | Your own screen recordings for personal study |
| Vertical phone video | Rotation flags, vertical layout | Your own recordings |
| Low resolution (480p or less) or heavily compressed | Graceful degradation | Re-encode any clip with ffmpeg |
| Slow-motion replay on its own | Slow-motion detection | Broadcast replays |

No footage? Generate synthetic clips with known ground truth:

```
make synthetic   # writes tests/data/synthetic/*.mp4|mov|webm|mkv + ground_truth.json
```
