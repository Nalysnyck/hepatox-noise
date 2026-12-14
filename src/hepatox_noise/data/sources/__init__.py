"""Первинні джерела: отримання й розбір зовнішніх наборів.

Кожен модуль працює з одним джерелом (DILIrank, DILIst, LiverTox, PubChem
BioAssay) і пише у шар `02_interim`. Усі вони — одноразові й запускаються
вручну: `python -m hepatox_noise.data.sources.<модуль>`.
"""
