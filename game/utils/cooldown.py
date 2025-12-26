import time

class Cooldown:
    def __init__(self, cooldown_seconds=0.6):
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger = {}

    def ready(self, key_name: str) -> bool:
        now = time.time()
        last = self._last_trigger.get(key_name, 0)
        if now - last >= self.cooldown_seconds:
            self._last_trigger[key_name] = now
            return True
        return False

    def set(self, key_name: str):
        self._last_trigger[key_name] = time.time()
