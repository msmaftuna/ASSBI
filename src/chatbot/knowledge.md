# ASSBI Knowledge Base

<!-- Each "## question" block is one retrievable FAQ entry. The chatbot matches a
user query against the questions + answers using TF-IDF cosine similarity. -->

## What is ASSBI?
ASSBI (AI-Powered Smart Surveillance & Business Intelligence) is a prototype that
turns a public-space camera feed into business intelligence. It detects people and
vehicles with YOLO11, tracks them across frames, counts crowds, flags anomalies,
forecasts short-term demand, and surfaces everything through KPIs and a dashboard.

## What is an AI monitoring system?
An AI monitoring system continuously analyses live or recorded video using computer
vision models instead of relying on a human watching screens. It automatically
detects objects of interest (people, vehicles), measures crowd levels, raises alerts
on unusual patterns, and feeds the results to dashboards for decision-making in
places like universities, public streets, transport hubs and commercial areas.

## How does YOLO11 work?
YOLO ("You Only Look Once") is a single-pass object detector: it processes the whole
image in one forward pass of a convolutional neural network and predicts bounding
boxes and class probabilities directly. YOLO11 is anchor-free and optimised for speed
and accuracy, so it can run in real time even on modest hardware. In ASSBI we use the
smallest variant, yolo11n, which downloads as a ~6 MB weights file.

## What is OpenCV used for here?
OpenCV is the computer-vision plumbing. It reads frames from the video
(cv2.VideoCapture), gives us each frame as a NumPy array, lets us draw bounding boxes,
track IDs and zone overlays, and writes the annotated demo video. It is the glue
between the raw video and the YOLO model.

## What is object tracking and BoT-SORT?
Detection alone tells you "there is a person here in this frame". Tracking links those
detections across frames so the same person keeps one stable ID, which lets us measure
dwell time and movement between zones. ASSBI uses Ultralytics' built-in BoT-SORT
tracker, which combines motion (Kalman filter) and appearance cues to maintain IDs.

## How does crowd counting work?
For every frame we count how many tracked objects are classified as "person". We
aggregate those instantaneous counts to per-second and per-minute occupancy and store
them as a time series, which drives the dashboard KPIs and charts.

## How does anomaly detection work? (anomalies, alerts, surges)
We compute a rolling mean and standard deviation of the per-minute people count and
flag any minute that falls outside a +/- 2-sigma band. A surge above the band can
indicate crowding or an incident; a drop below it can indicate a camera or feed
problem. Each flagged minute is stored with a timestamp and a human-readable reason.

## What predictive analytics and forecast does ASSBI do?
It fits a Holt-Winters exponential smoothing model to the per-minute people-count
series and produces a forecast of the next 30 minutes with a confidence interval. This supports
proactive staffing and crowd-control decisions instead of purely reactive responses.

## What does the dashboard show?
The Power BI dashboard has an operations overview (KPI cards for current count, peak
and anomalies, plus a people-count time series and a zone-occupancy breakdown), a zone
drilldown (dwell-time distribution and longest dwells), and an anomaly log table.

## What is the role of the AI chatbot?
The chatbot is a lightweight assistant that answers questions about the system and the
surveillance data using retrieval over this knowledge base. It demonstrates how an
operator could query "what is anomaly detection?" or "what does the dashboard show?"
in natural language instead of reading documentation.

## What data does the pipeline store?
Structured facts go into a SQLite database: events_raw (one row per detection per
frame), events_minute (the per-minute time series), zone_occupancy, tracks, anomalies
and forecast. The same tables are mirrored as CSV files so Power BI can load them
without a database driver.

## What are the privacy and governance considerations?
ASSBI counts and tracks anonymous objects; it does not identify individuals. For real
deployment the design calls for face blurring, short retention windows, data
minimisation, a clear lawful basis under GDPR and Uzbekistan's Law on Personal Data
(No. ZRU-547), a Data Protection Impact Assessment, and a documented accountability map
for operators and data controllers.

## What are the benefits of smart surveillance?
It improves public safety through early crowd-incident detection, optimises staffing
and space usage via occupancy and dwell analytics, supports data-driven planning with
historical trends and forecasts, and reduces the burden on human operators by
automating routine monitoring.

## What are YOLO11's limitations?
It can miss small, distant or heavily occluded subjects, accuracy drops in poor
lighting or crowded overlapping scenes, and the nano model trades some accuracy for
speed. Tracking IDs can also switch when people cross or are briefly hidden.
