Documenting Limitations of this project:

1.  Current implementation uses a fixed feature share threshold (20%) 
    to determine dataset-level drift. A more robust approach would use 
    an importance-weighted drift score that accounts for both which 
    features drifted and how severely. This is planned for Phase 2.

    In `_ks_fallback` function in drift_detector.py, 20% threshold was used. in `_evidently` function, 50% was the default 
    used by evidently. The reasoning behind these thresholds weret hat most dataset drift are statistical noise and pose no
    downstream problem. However, it is possible that a single feature encounter a significant drift which requires us to retrain 
    our model to account for such changes in future predictions

2.  Current implementation is completely stateless The agent do not possess memory of past events like retraining, details of drift that
    had occured previously. 

3. When concept drift occurs, we use really short window to capture the fundamental change in r/s. But this would increase the variance of
   the model's predictions. We want the model to generalise and not overfit. Therefore, we eventually need to retrain the model on longer horizon
   future data. (No convo with Claude)

    