import os
import json
import time
import threading
from datetime import datetime, timezone
from typing import Optional, Union, Any, Callable

try:
    import cv2
except ImportError:
    cv2 = None
import paho.mqtt.client as mqtt
import requests

import config
from logger import logger


# ============================================================
# HTTP REST BACKEND CLIENT
# ============================================================

def _auth_headers(device_id: str) -> dict:
    """
    Header di autenticazione della telecamera verso il backend.

    Solo "Authorization: Bearer te_..." (config.device_token): l'id da solo non è un
    segreto e il backend non lo accetta. Senza token le richieste partono senza
    credenziali e il backend risponde 401.
    """
    token = config.device_token(device_id) if hasattr(config, "device_token") else None
    if not token:
        logger.error(f"Nessun token per '{device_id}' in device_secrets.json: il backend rifiuterà la richiesta.")
        return {}
    return {"Authorization": f"Bearer {token}"}


def verify_handshake(device_id: Optional[str] = None, backend_url: Optional[str] = None) -> bool:
    """
    Verifica all'avvio che la telecamera sia registrata ed attiva a sistema.

    Endpoint: GET /devices/me (oppure GET /api/vision/me)
    Header: Authorization: Bearer <token>
    """
    result, last_error = _try_handshake(device_id, backend_url)
    if result is None:
        logger.warning(
            f"Handshake backend non completato ({last_error}). "
            f"Il sistema continuerà in modalità autonoma."
        )
    return result is True


def _try_handshake(device_id: Optional[str] = None, backend_url: Optional[str] = None):
    """
    Un tentativo di handshake. Ritorna (esito, ultimo_errore):
    True = autorizzata, False = rifiutata dal backend (401/403, inutile
    ritentare), None = backend non raggiungibile o risposta inattesa.
    """
    mac = device_id or config.DEVICE_ID
    base_url = backend_url or getattr(config, "BACKEND_HTTP_URL", f"http://{config.BACKEND_HTTP_HOST}:{config.BACKEND_HTTP_PORT}")
    headers = _auth_headers(mac)
    timeout = getattr(config, "HTTP_TIMEOUT_SECONDS", 10)

    # Lista degli endpoint da testare (/devices/me e fallback a /api/vision/me)
    endpoints = [
        getattr(config, "BACKEND_ME_URL", f"{base_url}/devices/me"),
        f"{base_url}/api/vision/me",
        f"{base_url}/devices/me",
    ]
    # Rimuovi duplicati preservando l'ordine
    unique_endpoints = list(dict.fromkeys(endpoints))

    last_error = None
    for url in unique_endpoints:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout, verify=getattr(config, "BACKEND_TLS_VERIFY", True))
            if resp.status_code == 200:
                data = resp.json()
                zone = data.get("zone", "Zona non specificata")
                status = data.get("status", "ok")
                dev_type = data.get("type", "camera")
                logger.info(
                    f"Handshake backend RIUSCITO ({url}): "
                    f"Telecamera '{mac}' autorizzata per zona '{zone}' (status={status}, tipo={dev_type})"
                )
                return True, None
            elif resp.status_code == 401:
                if "Authorization" in headers:
                    logger.error(
                        f"Handshake fallito (HTTP 401 Unauthorized): il token di '{mac}' "
                        f"non è valido o è stato revocato (device_secrets.json)."
                    )
                else:
                    logger.error(
                        f"Handshake fallito (HTTP 401 Unauthorized): '{mac}' senza token in "
                        f"device_secrets.json."
                    )
                return False, None
            elif resp.status_code == 403:
                logger.error(
                    f"Handshake fallito (HTTP 403 Forbidden): "
                    f"Il dispositivo '{mac}' esiste ma non è configurato come 'camera'!"
                )
                return False, None
            elif resp.status_code in (404, 405):
                # Endpoint non trovato su questa rotta, prova il prossimo
                continue
            else:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except requests.exceptions.RequestException as e:
            last_error = str(e)
            break

    return None, last_error or "nessun endpoint di handshake trovato (HTTP 404/405)"


def start_handshake_retry(
    device_id: str,
    stop_event: threading.Event,
    ready: Optional[Callable[[], bool]] = None,
    interval: Optional[float] = None,
) -> threading.Thread:
    """
    Handshake in background, ritentato finché il backend non risponde.

    All'accensione la rete può non essere ancora pronta quando parte main.py:
    un solo tentativo lascerebbe la telecamera non annunciata fino al riavvio.
    Con 'ready' l'handshake parte solo quando la telecamera manda frame, così
    una zona senza telecamera non si annuncia al backend.
    Si ferma al primo esito definitivo (autorizzata o rifiutata) o a stop_event.
    """
    interval = float(interval if interval is not None else getattr(config, "HANDSHAKE_RETRY_SECONDS", 30))

    def _run():
        warned = False
        while not stop_event.is_set():
            if ready is not None and not ready():
                stop_event.wait(1.0)
                continue
            result, last_error = _try_handshake(device_id)
            if result is not None:
                return
            if not warned:
                logger.warning(
                    f"Handshake backend non completato per '{device_id}' ({last_error}). "
                    f"Nuovo tentativo ogni {interval:.0f}s, nel frattempo il sistema lavora in autonomia."
                )
                warned = True
            stop_event.wait(interval)

    thread = threading.Thread(target=_run, name=f"Handshake-{device_id}", daemon=True)
    thread.start()
    return thread


def upload_snapshot(frame_or_path: Any, device_id: Optional[str] = None) -> Optional[str]:
    """
    Carica il frame JPG dell'evento sul backend per renderlo visibile nella dashboard.

    Endpoint: POST /api/vision/snapshot
    Header: Authorization: Bearer <token>
    Content-Type: multipart/form-data
    Body: file binario immagine con chiave 'file' (es. snapshot.jpg)
    Ritorna: URL pubblico della foto salvata (da inserire in 'frame_url' MQTT), oppure None in caso di errore.
    """
    mac = device_id or config.DEVICE_ID
    url = getattr(config, "BACKEND_SNAPSHOT_URL", f"{config.BACKEND_HTTP_URL}/api/vision/snapshot")
    headers = _auth_headers(mac)
    timeout = getattr(config, "HTTP_TIMEOUT_SECONDS", 10)

    try:
        if isinstance(frame_or_path, str):
            if not os.path.isfile(frame_or_path):
                logger.error(f"File snapshot non trovato per upload: {frame_or_path}")
                return None
            with open(frame_or_path, "rb") as f:
                image_bytes = f.read()
            filename = os.path.basename(frame_or_path)
        else:
            # È un frame OpenCV (numpy ndarray)
            if cv2 is None:
                logger.error("OpenCV (cv2) non disponibile per codificare il frame in memoria.")
                return None
            success, encoded = cv2.imencode(".jpg", frame_or_path)
            if not success:
                logger.error("Codifica frame JPG fallita per upload snapshot.")
                return None
            image_bytes = encoded.tobytes()
            filename = f"snapshot_{int(time.time())}.jpg"

        files = {"file": (filename, image_bytes, "image/jpeg")}
        resp = requests.post(url, headers=headers, files=files, timeout=timeout, verify=getattr(config, "BACKEND_TLS_VERIFY", True))

        if resp.status_code == 200:
            data = resp.json()
            snapshot_url = data.get("url")
            logger.info(f"Snapshot caricato con successo: {snapshot_url}")
            return snapshot_url
        else:
            logger.warning(f"Errore upload snapshot HTTP ({resp.status_code}): {resp.text[:200]}")
            return None

    except Exception as e:
        logger.warning(f"Eccezione durante l'upload dello snapshot a {url}: {e}")
        return None


def upload_video_clip(clip_path: str, reason: str = "alert", device_id: Optional[str] = None) -> Optional[dict]:
    """
    Carica la clip video MP4 registrata sul backend.

    Endpoint: POST /api/vision/clip
    Header: Authorization: Bearer <token>
    Content-Type: multipart/form-data
    Body: file video con chiave 'file' (es. clip.mp4)
    """
    mac = device_id or config.DEVICE_ID
    url = getattr(config, "BACKEND_CLIP_URL", getattr(config, "BACKEND_VIDEO_UPLOAD_URL", f"{config.BACKEND_HTTP_URL}/api/vision/clip"))
    headers = _auth_headers(mac)
    timeout = getattr(config, "HTTP_TIMEOUT_SECONDS", 20)

    if not os.path.isfile(clip_path):
        logger.error(f"File clip video non trovato: {clip_path}")
        return None

    try:
        with open(clip_path, "rb") as fh:
            files = {"file": (os.path.basename(clip_path), fh, "video/mp4")}
            data = {
                "device_id": mac,
                "event_type": reason,
                "timestamp": int(time.time()),
            }
            resp = requests.post(url, headers=headers, files=files, data=data, timeout=timeout, verify=getattr(config, "BACKEND_TLS_VERIFY", True))

        if resp.status_code == 200:
            result = resp.json()
            logger.info(
                f"Clip video caricata con successo: {result.get('video_url')} "
                f"(associata a evento ID: {result.get('event_id')})"
            )
            return result
        else:
            logger.warning(f"Errore upload clip video ({resp.status_code}): {resp.text[:200]}")
            return None

    except Exception as e:
        logger.error(f"Eccezione durante l'upload della clip video a {url}: {e}")
        return None


# ============================================================
# MQTT
# ============================================================

def build_mqtt_client(client_id: Optional[str] = None, retry: bool = False, device_id: Optional[str] = None):
    """
    Crea e connette il client MQTT della Vision Node.

    Con device_id la connessione è QUELLA telecamera: utente = device_id e password =
    il suo token (config.device_token). Il broker le permette di pubblicare solo sotto
    parco/<device_id>/..., quindi ogni telecamera ha la propria connessione, con
    client_id "<MQTT_CLIENT_ID>-<device_id>" (due connessioni con lo stesso client_id
    si sconnetterebbero a vicenda). Una telecamera senza token non si collega: il
    broker rifiuta i client anonimi. Senza device_id (script di test) valgono
    MQTT_USERNAME/MQTT_PASSWORD di config, se presenti.
    Con config.MQTT_TLS la connessione è cifrata e il broker è verificato con MQTT_CA_CERT.

    Con retry=True, se il broker non è raggiungibile il client viene restituito
    comunque e paho ritenta la connessione in background (es. rete non ancora
    pronta all'accensione). Con retry=False (script di test) ritorna None.
    """
    if not getattr(config, "MQTT_ENABLED", True):
        logger.warning("MQTT disabilitato in config.py (modalità offline).")
        return None

    base_cid = getattr(config, "MQTT_CLIENT_ID", "treeeyes-vision-node")
    cid = client_id or (f"{base_cid}-{device_id}" if device_id else base_cid)

    try:
        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=cid,
            protocol=mqtt.MQTTv5,
        )
    except (AttributeError, TypeError):
        client = mqtt.Client(
            client_id=cid,
            protocol=mqtt.MQTTv5,
        )

    token = config.device_token(device_id) if device_id and hasattr(config, "device_token") else None
    if token:
        mqtt_username, mqtt_password = device_id, token
    elif device_id:
        logger.error(
            f"Nessun token per '{device_id}' in device_secrets.json: MQTT disattivato per questa "
            f"telecamera (il broker accetta solo id + token). Generarlo in webapp: "
            f"Amministrazione -> Registrazione -> Token dei dispositivi."
        )
        return None
    else:
        mqtt_username = getattr(config, "MQTT_USERNAME", None)
        mqtt_password = getattr(config, "MQTT_PASSWORD", None)

    if not getattr(config, "MQTT_TLS", True):
        logger.warning("MQTT_TLS = False: il broker del server accetta solo TLS sulla 8883.")
    else:
        ca = getattr(config, "MQTT_CA_CERT", None)
        if not ca or not os.path.exists(ca):
            # Mai TLS senza verificare il broker: cifrerebbe verso chiunque risponda
            logger.error(f"MQTT_TLS attivo ma la CA del broker non c'è ({ca}): MQTT disattivato.")
            return None
        client.tls_set(ca_certs=ca)

    if mqtt_username and mqtt_password:
        client.username_pw_set(
            mqtt_username,
            mqtt_password,
        )

    if retry:
        client.reconnect_delay_set(min_delay=1, max_delay=30)
        _log_mqtt_connection_state(client, cid)

    try:
        client.connect(
            config.MQTT_BROKER_HOST,
            config.MQTT_BROKER_PORT,
            keepalive=60,
        )
        client.loop_start()

        if not retry:
            logger.info(
                f"MQTT connesso a {config.MQTT_BROKER_HOST}:{config.MQTT_BROKER_PORT} (client_id={cid})"
            )
        return client

    except Exception as e:
        if not retry:
            logger.warning(
                f"Errore connessione MQTT ({e}): broker non raggiungibile. "
                f"Il sistema continuerà in locale senza MQTT."
            )
            return None

        # connect() ha già memorizzato host/porta: il thread di loop_start()
        # ritenta da solo (retry_first_connection) con attesa crescente.
        client.loop_start()
        logger.warning(
            f"Errore connessione MQTT ({e}): broker non raggiungibile. "
            f"Nuovi tentativi in background, nel frattempo il sistema lavora in locale."
        )
        return client


def _log_mqtt_connection_state(client, cid):
    """Logga connessione/disconnessione del broker (firme callback paho v1 e v2)."""
    def on_connect(_client, _userdata, _flags, reason_code, *args):
        if reason_code == 0:
            logger.info(
                f"MQTT connesso a {config.MQTT_BROKER_HOST}:{config.MQTT_BROKER_PORT} (client_id={cid})"
            )
        else:
            logger.warning(f"Connessione MQTT rifiutata dal broker: {reason_code}")

    def on_disconnect(_client, _userdata, *args):
        logger.warning("MQTT disconnesso dal broker: nuovi tentativi in background.")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect


def _mqtt_connected(mqtt_client) -> bool:
    return mqtt_client is not None and mqtt_client.is_connected()


# ============================================================
# PUBBLICAZIONE EVENTI ALLARME
# ============================================================

def publish_event(
    mqtt_client,
    danger_type: str,
    confidence: float,
    frame_url: Optional[str] = None,
    description: Optional[str] = None,
    device_id: Optional[str] = None,
):
    """
    Pubblica un allarme istantaneo via MQTT secondo la specifica.

    Il device_id è quello della telecamera che ha generato l'evento (Zona A o
    Zona B): determina sia il campo 'device_id' del payload sia il topic.

    Topic: parco/<device_id>/camera
    QoS: 1
    Payload JSON:
    {
      "device_id": "treeeyes_zona_a",
      "type": "alert",
      "val_number": 1,
      "alert_type": "segnale_aiuto",
      "confidence": 0.95,
      "frame_url": "http://<IP_SERVER>:8000/static/snapshots/...",
      "sampling_time": "2026-09-25T15:30:00Z"
    }
    """
    dev = device_id or config.DEVICE_ID

    # Nessuna segnalazione sotto la confidenza minima, da qualunque punto arrivi
    min_conf = getattr(config, "ALERT_MIN_CONF", 0.30)
    if float(confidence) <= min_conf:
        logger.info(f"Allarme {danger_type} ({dev}) scartato: conf={float(confidence):.2f} <= {min_conf:.2f}")
        return False

    topic = f"parco/{dev}/camera"
    sampling_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {
        "device_id": dev,
        "type": "alert",
        "val_number": 1,
        "alert_type": danger_type,
        "confidence": round(float(confidence), 2),
        "sampling_time": sampling_time,
    }

    if frame_url:
        payload["frame_url"] = frame_url

    if description:
        payload["description"] = description

    if mqtt_client is None:
        logger.debug(f"MQTT offline: allarme {danger_type} ({dev}) non inviato al broker.")
        return False

    try:
        message = json.dumps(payload, ensure_ascii=False)
        result = mqtt_client.publish(
            topic,
            message,
            qos=1,
        )

        # Broker momentaneamente irraggiungibile: con QoS 1 paho tiene il
        # messaggio in coda e lo invia alla riconnessione.
        if result.rc == mqtt.MQTT_ERR_NO_CONN:
            logger.warning(f"MQTT non connesso: allarme {danger_type} ({dev}) in coda, partirà alla riconnessione.")
            return False

        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            logger.error(f"Errore pubblicazione MQTT su {topic} (rc={result.rc})")
            return False

        logger.info(
            f"Allarme MQTT inviato [{dev}]: {danger_type} (conf={float(confidence):.2f}, frame_url={frame_url})"
        )
        logger.debug(f"MQTT payload: {message}")
        return True

    except Exception as e:
        logger.error(f"Errore pubblicazione evento MQTT: {e}")
        return False


# ============================================================
# PRESENZA (ACCENSIONE LUCI DI ZONA)
# ============================================================

def publish_presence(mqtt_client, person_count: int = 1, device_id: Optional[str] = None) -> bool:
    """
    Segnala al backend che la telecamera vede almeno una persona nella propria
    zona, così il backend accende le luci di quella zona.

    NON è un allarme: niente snapshot/clip, e il backend non lo salva come
    evento (non compare in webapp).

    Topic: parco/<device_id>/presence
    QoS: 1
    Payload JSON:
    {
      "device_id": "treeeyes_zona_a",
      "type": "presence",
      "presence": true,
      "person_count": 2,
      "sampling_time": "2026-09-25T15:30:00Z"
    }
    """
    dev = device_id or config.DEVICE_ID
    topic = f"parco/{dev}/presence"

    payload = {
        "device_id": dev,
        "type": "presence",
        "presence": True,
        "person_count": int(person_count),
        "sampling_time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    # Presenza e heartbeat descrivono lo stato attuale: inutile accodarli per
    # inviarli in ritardo alla riconnessione.
    if not _mqtt_connected(mqtt_client):
        logger.debug(f"MQTT offline: presenza ({dev}) non inviata al broker.")
        return False

    try:
        result = mqtt_client.publish(topic, json.dumps(payload, ensure_ascii=False), qos=1)
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            logger.error(f"Errore pubblicazione presenza MQTT su {topic} (rc={result.rc})")
            return False

        logger.info(f"Presenza MQTT inviata [{dev}]: persone={int(person_count)}")
        return True

    except Exception as e:
        logger.error(f"Errore pubblicazione presenza MQTT: {e}")
        return False


# ============================================================
# HEARTBEAT PERIODICO (BATTITO CARDIACO)
# ============================================================

def publish_heartbeat(mqtt_client, device_id: Optional[str] = None) -> bool:
    """
    Pubblica un battito cardiaco (heartbeat) periodico via MQTT secondo la specifica TreeEyes:

    Topic: parco/<MAC_TELECAMERA>/heartbeat
    QoS: 1
    Payload JSON:
    {
      "device_id": "<MAC_TELECAMERA>",
      "type": "heartbeat"
    }
    """
    mac = device_id or config.DEVICE_ID
    # Topic sempre derivato dal device_id della telecamera (una per zona),
    # così ogni telecamera ha il proprio heartbeat indipendente.
    topic = f"parco/{mac}/heartbeat"

    payload = {
        "device_id": mac,
        "type": "heartbeat",
    }

    if mqtt_client is None:
        logger.debug(f"MQTT offline: heartbeat non inviato al broker per {mac}.")
        return False

    try:
        message = json.dumps(payload, ensure_ascii=False)
        result = mqtt_client.publish(
            topic,
            message,
            qos=1,
        )

        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            logger.error(f"Errore pubblicazione heartbeat MQTT su {topic} (rc={result.rc})")
            return False

        logger.info(f"Heartbeat MQTT inviato: topic={topic}, device_id={mac}")
        logger.debug(f"Heartbeat payload: {message}")
        return True

    except Exception as e:
        logger.error(f"Errore durante l'invio dell'heartbeat MQTT: {e}")
        return False


class HeartbeatService:
    """
    Gestore thread in background per l'invio del battito cardiaco (heartbeat) periodico.
    Evita che la telecamera venga considerata offline dal backend TreeEyes in assenza di allarmi.

    is_active (opzionale) dice se la telecamera sta davvero mandando frame:
    finché è False l'heartbeat è sospeso, così il backend vede online solo le
    zone con una telecamera funzionante. Alla ripresa il primo invio è immediato.
    """

    def __init__(
        self,
        mqtt_client,
        interval: Optional[float] = None,
        device_id: Optional[str] = None,
        is_active: Optional[Callable[[], bool]] = None,
    ):
        self.mqtt_client = mqtt_client
        self.interval = float(
            interval
            if interval is not None
            else getattr(config, "HEARTBEAT_INTERVAL_SECONDS", 60)
        )
        self.device_id = device_id or config.DEVICE_ID
        self.is_active = is_active
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """Avvia il thread in background per l'heartbeat periodico."""
        if not getattr(config, "MQTT_ENABLED", True) or self.mqtt_client is None:
            logger.warning("Heartbeat non avviato: MQTT disabilitato o client non connesso.")
            return self

        if self._thread is not None and self._thread.is_alive():
            logger.warning("Heartbeat thread già attivo.")
            return self

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="HeartbeatThread",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            f"Heartbeat service avviato (intervallo: {self.interval}s, topic: parco/{self.device_id}/heartbeat)."
        )
        return self

    def stop(self, timeout: float = 2.0):
        """Arresta il thread dell'heartbeat in modo tempestivo e sicuro."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            logger.info("Heartbeat service arrestato.")

    def _run(self):
        # Controllo ogni secondo, invio ogni 'interval': così l'heartbeat parte
        # subito quando la telecamera (o il broker) torna disponibile.
        # last_sent = None significa "zona non annunciata": il prossimo invio è immediato.
        last_sent = None
        active = None
        while True:
            try:
                now_active = self.is_active is None or bool(self.is_active())
                if now_active != active:
                    if active is not None or not now_active:
                        state = "ripreso" if now_active else "sospeso (telecamera senza segnale)"
                        logger.info(f"Heartbeat {self.device_id} {state}.")
                    active = now_active
                    last_sent = None

                if active and _mqtt_connected(self.mqtt_client):
                    now = time.time()
                    if last_sent is None or now - last_sent >= self.interval:
                        publish_heartbeat(self.mqtt_client, self.device_id)
                        last_sent = now
                elif active:
                    # Broker giù: alla riconnessione l'heartbeat riparte subito
                    last_sent = None
            except Exception as e:
                logger.error(f"Errore ciclo heartbeat: {e}")

            # Attende o termina subito alla chiamata di stop()
            if self._stop_event.wait(1.0):
                break


def start_heartbeat(
    mqtt_client,
    interval: Optional[float] = None,
    device_id: Optional[str] = None,
    is_active: Optional[Callable[[], bool]] = None,
) -> HeartbeatService:
    """Helper per istanziare e avviare il servizio di heartbeat in background."""
    service = HeartbeatService(mqtt_client, interval=interval, device_id=device_id, is_active=is_active)
    return service.start()


# ============================================================
# TELEGRAM
# ============================================================

def notify_telegram(message: str):
    """
    Invia una notifica Telegram opzionale se abilitata in config.py.
    """
    telegram_enabled = getattr(config, "TELEGRAM_ENABLED", False)
    if not telegram_enabled:
        return False

    bot_token = getattr(config, "TELEGRAM_BOT_TOKEN", None)
    chat_id = getattr(config, "TELEGRAM_CHAT_ID", None)

    if not bot_token or not chat_id:
        logger.warning("Telegram abilitato ma TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID mancanti.")
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    data = {"chat_id": chat_id, "text": message}

    try:
        response = requests.post(url, data=data, timeout=10)
        if response.ok:
            logger.info("Notifica Telegram inviata con successo.")
            return True
        logger.warning(f"Errore Telegram: HTTP {response.status_code}")
    except Exception as e:
        logger.warning(f"Errore invio notifica Telegram: {e}")

    return False