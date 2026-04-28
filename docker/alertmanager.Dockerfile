# Wraps prom/alertmanager so the YAML can read secrets from environment
# variables via envsubst. Alertmanager itself has no env-expansion (upstream
# maintainers declined the feature). We render the template at startup.
FROM prom/alertmanager:v0.27.0 AS am

FROM alpine:3.19
RUN apk add --no-cache gettext ca-certificates tzdata \
    && addgroup -S alertmanager \
    && adduser -S -G alertmanager alertmanager \
    && mkdir -p /alertmanager /etc/alertmanager \
    && chown -R alertmanager:alertmanager /alertmanager /etc/alertmanager
COPY --from=am /bin/alertmanager /bin/alertmanager
COPY --from=am /bin/amtool /bin/amtool
COPY docker/alertmanager-entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh
USER alertmanager
EXPOSE 9093 9094
ENTRYPOINT ["/entrypoint.sh"]
CMD ["--config.file=/etc/alertmanager/alertmanager.yml", "--storage.path=/alertmanager"]
