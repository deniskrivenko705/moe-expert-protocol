"""Иерархия ошибок UEA."""


class UEAError(Exception):
    """Базовая ошибка UEA."""


class PackageError(UEAError):
    """Некорректный или повреждённый пакет эксперта."""


class SchemaError(PackageError):
    """Нарушение JSON Schema (manifest / passport / telemetry)."""


class ChecksumError(PackageError):
    """Несовпадение контрольных сумм."""


class SandboxError(PackageError):
    """Нарушение политики безопасности пакета."""


class ValidationError(UEAError):
    """Пакет не прошёл валидацию."""


class InstallError(UEAError):
    """Установочный протокол завершился отказом."""


class RoutingError(UEAError):
    """Ошибка роутера или реестра экспертов."""
