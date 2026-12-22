"""Optional MQTT publisher (enabled when MQTT_HOST is set).

Topics (prefix defaults to "hailo418"):
  <prefix>/availability   online | offline (retained, last will)
  <prefix>/status         status JSON incl. "healthy" and "reason" (retained)
"""
import json
import logging
import os
import threading

import health

log = logging.getLogger("hailo418.mqtt")


def start(status, stop, interval=30):
    host = os.environ.get("MQTT_HOST", "").strip()
    if not host:
        log.info("MQTT disabled (MQTT_HOST not set)")
        return None
    import paho.mqtt.client as mqtt

    prefix = os.environ.get("MQTT_TOPIC_PREFIX", "hailo418").strip("/") or "hailo418"
    port = int(os.environ.get("MQTT_PORT", "1883") or 1883)
    avail = f"{prefix}/availability"

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{prefix}-sidecar")
    user = os.environ.get("MQTT_USER", "").strip()
    if user:
        client.username_pw_set(user, os.environ.get("MQTT_PASSWORD", ""))
    client.will_set(avail, "offline", qos=1, retain=True)

    def on_connect(c, _userdata, _flags, reason_code, _props):
        if reason_code.is_failure:
            log.warning("MQTT connect failed: %s", reason_code)
        else:
            log.info("MQTT connected to %s:%s", host, port)
            c.publish(avail, "online", qos=1, retain=True)

    client.on_connect = on_connect
    client.reconnect_delay_set(1, 60)
    client.connect_async(host, port, keepalive=60)
    client.loop_start()

    def run():
        while True:
            snap = status.snapshot()
            snap["healthy"], snap["reason"] = health.evaluate(snap)
            client.publish(f"{prefix}/status", json.dumps(snap), qos=0, retain=True)
            if stop.wait(interval):
                break
        client.publish(avail, "offline", qos=1, retain=True)
        client.loop_stop()
        client.disconnect()

    t = threading.Thread(target=run, name="mqtt", daemon=True)
    t.start()
    return t
