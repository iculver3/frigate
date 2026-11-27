# Build with the matching application and independently verified worker images.
ARG WORKER_IMAGE
ARG APP_IMAGE
FROM ${WORKER_IMAGE} AS weights
FROM ${APP_IMAGE}
COPY --from=weights /opt/activity-v3/fall /opt/frigate/upload_activity_v3/fall
COPY --from=weights /opt/activity-v3/slip /opt/frigate/upload_activity_v3/slip
COPY --from=weights /opt/activity-v3/attribution-sources.json /opt/frigate/upload_activity_v3/
# The frozen scorer imports its checksum-verified sibling package by this name.
RUN ln -s /opt/frigate/upload_activity_v3/fall/research_runtime /opt/frigate/research_runtime
COPY frigate/jobs/activity_clip.py frigate/jobs/activity_runtime.py frigate/jobs/activity_upload_v3.py /opt/frigate/frigate/jobs/
COPY web/public/locales/en/views/activityAnalysis.json /opt/frigate/web/locales/en/views/activityAnalysis.json
ENV FRIGATE_EXPERIMENTAL_UPLOAD_V3=1
