"""阶段5共享的假 Redis：记录键值并模拟原子自增。"""


class FakeRedis:
    """内存版 RedisClient 替身：支持 incr/get_json/delete。"""

    def __init__(self) -> None:
        self.store: dict[str, int] = {}

    def incr(self, key: str, ttl_seconds: int | None = None) -> int:
        self.store[key] = self.store.get(key, 0) + 1
        return self.store[key]

    def incrby(self, key: str, amount: int, ttl_seconds: int | None = None) -> int:
        self.store[key] = self.store.get(key, 0) + int(amount)
        return self.store[key]

    def get_json(self, key: str):
        return self.store.get(key)

    def delete(self, key: str) -> bool:
        return self.store.pop(key, None) is not None
