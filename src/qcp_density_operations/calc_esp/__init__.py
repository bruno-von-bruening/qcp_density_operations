from .settings import ESPKernelSettings, RangeSeparationSettings


def __getattr__(name):
    # Keep the public driver import available without loading it for multipole jobs.
    if name == "ESP_driver":
        from .driver import ESP_driver
        return ESP_driver
    raise AttributeError(name)
