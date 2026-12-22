---
id: alert_rules
title: Alert Rules
---

import TrainingVideo from "@site/src/components/TrainingVideo";

Open **Alert Rules** in the main navigation as an administrator to tell CameraAI+ when to send a notification. For example, you can request a push when a person enters a loading dock after closing, or an email when a camera stops delivering frames. The NVR evaluates enabled rules even when the rule editor is closed.

Rules are separate from [Review alerts](/usage/review). A camera going offline can match a rule without creating a Review item. To change which tracked objects appear in the **Alerts** tab of Review, use [Review configuration](/configuration/review) instead.

## Example: notify when a person enters after closing

1. Set up [push or email delivery](/configuration/notifications). Enable notifications for the camera and make sure they are not suspended. For this example, the camera must have object detection enabled and a [named zone](/configuration/zones) that allows the tracked label `person`.
2. In **Alert Rules**, give the rule a name such as `Loading dock after closing`. Under **Rule section**, choose **Zone and area monitoring rules**, then **R16: Unauthorized time-of-day entry**.
3. Select the camera, the loading dock under **Monitoring zone**, and `person` under **Object classification**.
4. Set **Permitted from** to `08:00`, **Permitted until** to `18:00`, and **Time zone** to `America/New_York`. Leave **Active schedule** at **24 hours / 7 days**. An entry at 08:00 is permitted; an entry at 18:00 matches. Someone who entered at 17:55 and stayed past closing does not trigger this entry rule.
5. Choose a severity, cooldown, and at least one channel. Select **Enable rule**, then **Validate without sending** to check the configuration and camera prerequisites. Validation neither saves the rule nor sends a message. Select **Save rule** to start monitoring.

**Permitted hours** can cross midnight and use the time zone you enter for that rule. **Active schedule** is a separate filter: **Weekdays** and **Weekends** use the NVR's local time, not the camera's on-screen clock.

## Choose a condition

Only selectable rule types are implemented. Grayed-out entries in the catalog are planned, not features you can enable by changing camera settings. With **All cameras**, rules are evaluated per camera; selecting it does not give a camera a detector, label, zone, or audio input it lacks.

| Rule section | Available conditions | What to check |
| --- | --- | --- |
| Motion and inactivity | **R01** No motion detected; **R02** Motion detected | Use R01 for an absence of motion over a duration, not for a disconnected camera. Use R81 for loss of frames. |
| Zone and area | **R09** Area entered; **R10** Area exited; **R11** Area occupied; **R12** Area vacant; **R16** Unauthorized time-of-day entry | Choose a named zone. R09/R10 concern an individual object's transition. R11 matches the first qualifying object entering an empty zone; R12 matches the last one leaving or its track ending. A stationary tracked object still counts. |
| Object detection | **R22** Specified object detected | Choose a tracked classification or **Any tracked object**, the entire frame or a zone, and a minimum confidence if needed. |
| Behavioral and safety | **R37** Possible fall detected | Experimental live classifier, not uploaded-clip analysis. Requires `fall_detection.experimental_live_fall`, a verified local pose model, person tracking, and camera fall detection with shadow mode off. Use a fixed viewpoint; an ONVIF camera needs a confirmed fixed viewpoint and autotracking off. Confirm suspected falls on video. |
| Environmental detection | **R61** Possible smoke detected; **R62** Possible fire detected | Requires a visual model trained for `smoke` or `fire`/`flame`/`flames`, with the relevant label tracked by the camera and allowed in the selected zone. These rules do not replace certified alarms. |
| Audio detection | **R71** Loud noise detected; **R72** Extended loud noise; **R74** Possible glass breaking; **R75** Possible gunshot detected; **R77** Alarm detected | Enable [audio detection](/configuration/audio_detectors) on an input with the `audio` role. R71/R72 use a volume threshold (RMS); use the live audio meter to choose it. R72 requires continuous loudness. R74/R75/R77 require a matching label in `audio.listen`, such as `shatter`, `gunshot`, or `siren`, respectively. Volume alone does not identify the sound. |
| Camera health and system monitoring | **R81** Camera offline; **R82** Camera restored; **R83** Video stream frozen; **R84** Possible camera obstruction; **R85** Camera moved; **R89** Low frame rate; **R90** Recording failure; **R95** Camera connection instability | See [camera health conditions](#camera-health-conditions) below. These monitor the camera or recording stream rather than an object or zone. |
| Compound notification | **R101** Extended inactivity | Requires motion detection, object detection, and `person` tracking. Neither motion nor a person can be present for the duration (four hours by default). A stationary person counts as present; interrupted observation restarts the timer. |

### Camera health conditions

- **Offline vs. restored:** R81 waits until an enabled camera has delivered no frames for the configured duration. R82 matches when frames return after an observed outage, not when a camera first starts.
- **Frozen, obstructed, or moved:** R83 looks for new frames showing the same image; a perfectly still scene can look frozen. R84 looks for sustained loss of detail, while R85 looks for a lasting background shift. R84/R85 require a fixed camera with no ONVIF host or autotracking configured. After intentionally repositioning it, edit and save the movement rule to establish a new reference.
- **Low frame rate:** R89 compares incoming capture FPS, not detector inference speed. Set a threshold no higher than the camera's configured capture target and a duration long enough to ignore brief dips.
- **Recording failure:** R90 needs an enabled recording stream and matching recording input. It detects missing usable segments or a save failure. An empty event-only timeline is not itself a failure.
- **Connection instability:** R95 counts separate disconnections within a rolling window. Retries during one continuous outage count once.

## Manage rules and check delivery

New rules start paused unless you select **Enable rule**. In **Saved rules**, use **Pause** or **Activate** without deleting the definition. **Clone** opens a paused copy that you can edit and save separately. Editing a saved rule resets its condition timers. Deleting a rule does not remove its existing match history.

**Duration threshold** controls how long a condition must hold before it matches. **Alert cooldown** limits how often the same rule can notify for the same camera (30 minutes by default). For duration-based rules that offer **Repeat while the condition remains active**, set a positive cooldown to space the reminders.

Use **Recent matches** to distinguish a condition that never matched from a delivery problem:

- **No match:** Check that the rule is enabled, that the active schedule includes the current time, and that camera notifications are enabled and not suspended. Check the rule's camera, zone, labels, duration, and cooldown before testing the delivery channel.
- **Queued:** CameraAI+ queued the message for that channel. This does not confirm inbox or browser delivery.
- **Unavailable:** Check [notification setup](/configuration/notifications). Email needs configured recipients and a working SMTP or SendGrid provider. Push needs a registered browser for a user with access to the camera. Use **Send a test notification** in **Settings → Notifications** to check the channel independently of the rule.

Email and push can be selected together. SMS and webhook delivery are not available in the rule builder.

## Training video

<TrainingVideo slug="alert-rules" title="Decide when to send a notification" nav="Sidebar Alert Rules icon, or /alert-rules (admins)" duration="2:30" />
