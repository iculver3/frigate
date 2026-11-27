---
title: CameraAI+
sidebar_label: Home
slug: /
description: Connect a camera, review recordings, and troubleshoot your CameraAI NVR.
---

CameraAI records video from your IP cameras and detects objects locally. Use the CameraAI+ guides to connect your first camera or find footage from one already recording.

## Connect your first camera

1. [Add a camera](./configuration/cameras.md#adding-a-camera-with-the-add-camera-wizard). The wizard tests the connection and lets you choose streams for detection and recording.
2. Open [Live view](./usage/live.md) to check the picture. If the feed stays blank, check the [stream troubleshooting guide](./troubleshooting/go2rtc.md).
3. [Configure recording and retention](./configuration/record.md) to choose what footage to keep and for how long.

## Find and save footage

Use [Review](./usage/review.md) to find alerts and detections. If you know the time but there was no alert, browse the camera’s [recording history](./usage/history.md). To save a clip beyond its retention period, [create an export](./usage/exports.md).

## Configure and troubleshoot

- [Configuration](./configuration/config.md): change a setting for every camera or override it for just one.
- [Home Assistant integration](./integrations/home-assistant.md) and [HTTP API reference](/integrations/api/frigate-http-api/): connect other applications.
- [Common error messages](./troubleshooting/common_errors.md): look up a log message and find the next check to run.

CameraAI+ is an independent edition of the [upstream documentation](https://docs.frigate.video/). The [Plus model service](./integrations/plus.md) is a separate, optional service.
