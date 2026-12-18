# Blink Study demo

A browser demo that watches eye closures as they develop. It reads a live camera or an uploaded video, tracks the face
with MediaPipe and finds each closure against the person's own open-eye level (after 30 s of calibration). When a closure
ends, one of two rules or one of seven models trained on UTA-RLDD reads 16 measurements of that one closure and says whether
it looks like a closure from an alert or a drowsy recording. While the eyes are still shut, only the length rule warns
(0.83 s or more). A second panel judges the last minute with the same kind of choice, and a third shows how the closures
line up with the minute readings.

A second page, `early.html` ("Early warning"), answers a different question: 0.2 s after an eye closure begins, will it last
1.0 s or more? One rule ("still closed") and seven models (`early_models.json`, learned from 12,733 closures of 60 participants)
give a warning while the eye is still shut; the answer is a measured length, not a state of drowsiness. On unseen people the
models were hardly better than the rule, and the page shows each one's figures. The two pages link to each other.

Live page: https://la2o.github.io/blink-study-demo/

- Video is processed inside your browser. Nothing is uploaded or stored.
- The face tracker is downloaded from Google's MediaPipe servers on first use.
- Research demonstration only. Not a medical or safety device; do not use it while driving.
