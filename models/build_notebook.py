"""Build SkinCancerSpotter_training.ipynb (for Google Colab) and a plain-script copy for local smoke tests.

Usage: python3 -I build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

CELLS = [
("md", """# SkinCancerSpotter — model training (PAD-UFES-20 + MILK10k)

Trains the three branches described in the README and then the triage layer:

1. **Image branch** — ResNet18 pretrained on ImageNet, fine-tuned on smartphone/clinical close-up photos.
2. **Questionnaire branch** — Random Forest on the PAD-UFES-20 clinical fields.
3. **Fusion branch** — RBF-kernel SVM on the CNN's 512-d image embedding plus the questionnaire features.
4. **Triage layer** — urgent threshold chosen on validation data for ≥ 0.95 malignant sensitivity.

**Before running:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all. A full run takes about 30–45 minutes; results are saved to Google Drive (`SkinCancerSpotter_out`).

**Data and licences** — cite both if any result is reported:
- PAD-UFES-20: Pacheco et al. (2020), *Data in Brief*, doi:10.1016/j.dib.2020.106221. Mendeley Data doi:10.17632/zr7vgbcyr2.1, CC BY 4.0.
- MILK10k: MILK study team, ISIC Archive, doi:10.34970/648456, CC BY-NC 4.0 (non-commercial use only). Only the clinical close-up photos are used, never the dermoscopic images.
"""),
("code", """import os
SMOKE = os.environ.get('SKINCANCERSPOTTER_SMOKE', '0') == '1'   # tiny run to test the pipeline
USE_MILK = True          # add MILK10k clinical close-ups to the image branch's training data
CROSS_FIT = False        # True: out-of-fold CNN embeddings for SVM training (about 3x slower, cleaner)
BALANCE_BLOCKS = True    # stop 512 image features from swamping the questionnaire features in the SVM
SEED, IMG, BATCH = 42, 224, 64
EPOCHS = 2 if SMOKE else 12
NUM_WORKERS = 0 if SMOKE else 2
DATA = os.environ.get('SKINCANCERSPOTTER_DATA', '/content/data')
OUT = os.environ.get('SKINCANCERSPOTTER_OUT', '/content/skincancerspotter_out')
CLASSES = ['BCC', 'SCC', 'ACK', 'SEK', 'MEL', 'NEV']   # PAD-UFES-20 diagnostic classes
MALIGNANT = ['BCC', 'SCC', 'MEL']"""),
("md", "## 0. Download the data\nBoth datasets come straight from their official hosts. Nothing is uploaded anywhere."),
("code", """import json, random, shutil, time, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd
random.seed(SEED); np.random.seed(SEED)
try:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/SkinCancerSpotter_out'
except Exception:
    pass
Path(DATA).mkdir(parents=True, exist_ok=True); Path(OUT).mkdir(parents=True, exist_ok=True)

PAD_URL = 'https://data.mendeley.com/public-files/datasets/zr7vgbcyr2/files/{}/file_downloaded'
PAD_FILES = {'metadata.csv': 'fa850265-57da-48f0-ba3e-998b3e44b1f6',
             'imgs_part_1.zip': '1cc2f71f-20a2-412d-b746-a9b9bc20c966',
             'imgs_part_2.zip': '559a60ed-5504-475d-996c-6a8bc253b5e7',
             'imgs_part_3.zip': '34dcdf8e-e5f1-4b35-aa0b-5135051ff852'}
MILK_URL = 'https://isic-archive.s3.amazonaws.com/dois/10.34970-648456/'
MILK_FILES = {'milk10k.zip': 'milk10k.zip', 'training_gt.csv': 'supplements/training_gt.csv',
              'training_input.csv': 'supplements/training_input.csv', 'training_supp.csv': 'supplements/training_supp.csv'}

def fetch(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print('downloading', dest.name, '...', flush=True)
    tmp = dest.with_name(dest.name + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})   # Mendeley rejects Python's default agent
    with urllib.request.urlopen(req) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)
    return dest

def unzip_flat(zpath, dest_dir):
    dest_dir = Path(dest_dir); dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.lower().endswith(('.png', '.jpg', '.jpeg')):
                target = dest_dir / Path(n).name
                if not target.exists():
                    with z.open(n) as src, open(target, 'wb') as dst:
                        shutil.copyfileobj(src, dst)

pad_dir, milk_dir = Path(DATA) / 'pad', Path(DATA) / 'milk'
pad_dir.mkdir(exist_ok=True); milk_dir.mkdir(exist_ok=True)
if not SMOKE:
    for name, fid in PAD_FILES.items():
        f = fetch(PAD_URL.format(fid), pad_dir / name)
        if name.endswith('.zip'):
            unzip_flat(f, pad_dir / 'images')
    if USE_MILK:
        for name, rel in MILK_FILES.items():
            f = fetch(MILK_URL + rel, milk_dir / name)
            if name.endswith('.zip'):
                unzip_flat(f, milk_dir / 'images')
print('PAD images :', len(list((pad_dir / 'images').glob('*.png'))))
print('MILK images:', len(list((milk_dir / 'images').glob('*.jpg'))))"""),
("md", """## 1. Labels and patient-level split

PAD-UFES-20 is split **by patient** (about 71 / 14 / 14 % train / validation / test), so no patient's photos appear on both sides.
All reported numbers come from the PAD test patients.

MILK10k is mapped onto PAD's six classes and used **only for the image branch**: 80 % for training, 20 % held back to test it on photos from another source (split by spot, because MILK10k gives no patient IDs):
BCC → BCC · melanoma → MEL · naevus → NEV · invasive SCC and keratoacanthoma → SCC · Bowen's disease (SCC in situ) → SCC, as in PAD ·
actinic keratosis → ACK · seborrhoeic keratosis → SEK. Other MILK10k diagnoses are dropped."""),
("code", """pad = pd.read_csv(pad_dir / 'metadata.csv')
pad['label'] = pad['diagnostic']
pad['path'] = [str(pad_dir / 'images' / f) for f in pad['img_id']]
pad = pad[pad['path'].map(os.path.exists)].reset_index(drop=True)

# The same seven patient groups as every earlier run. Newer scikit-learn versions split differently for the same seed,
# and choose_lines.py and web_export.py assume this split, so it is stored here instead of recomputed.
FOLD_OF = dict(zip('''PAT_10 PAT_100 PAT_1000 PAT_1006 PAT_1008 PAT_101 PAT_1013 PAT_1014 PAT_1017 PAT_1018 PAT_1019 PAT_1020 PAT_1021 PAT_1022 PAT_1026 PAT_1027 PAT_1029 PAT_1031 PAT_1033 PAT_1034 PAT_1035 PAT_1036 PAT_104 PAT_1042 PAT_1046 PAT_1051 PAT_1057 PAT_106 PAT_1061 PAT_1062 PAT_1063 PAT_1064 PAT_1065 PAT_1066 PAT_1067 PAT_1068 PAT_107 PAT_1070 PAT_1071 PAT_1072 PAT_1074 PAT_1075 PAT_108 PAT_1082 PAT_1088 PAT_1089 PAT_109 PAT_1090 PAT_1092 PAT_1093 PAT_1094 PAT_110 PAT_1100 PAT_1102 PAT_1105 PAT_1107 PAT_1109 PAT_1112 PAT_1113 PAT_1118 PAT_1119 PAT_112 PAT_1122 PAT_1124 PAT_1125 PAT_1127 PAT_1128 PAT_1129 PAT_113 PAT_1130 PAT_1132 PAT_1133 PAT_1136 PAT_1138 PAT_1139 PAT_114 PAT_1141 PAT_1145 PAT_1148 PAT_115 PAT_1151 PAT_1153 PAT_1158 PAT_1161 PAT_117 PAT_1170 PAT_1171 PAT_1172 PAT_1174 PAT_1176 PAT_1177 PAT_1179 PAT_118 PAT_1180 PAT_1181 PAT_1184 PAT_1185 PAT_1186 PAT_119 PAT_1190 PAT_1197 PAT_1198 PAT_120 PAT_1202 PAT_1203 PAT_1208 PAT_1209 PAT_121 PAT_1210 PAT_1215 PAT_1216 PAT_1217 PAT_1219 PAT_122 PAT_1220 PAT_1221 PAT_1222 PAT_1223 PAT_1229 PAT_123 PAT_1241 PAT_1242 PAT_1243 PAT_1244 PAT_1245 PAT_1246 PAT_1247 PAT_1249 PAT_1252 PAT_1255 PAT_1256 PAT_1257 PAT_1259 PAT_126 PAT_1260 PAT_1261 PAT_1264 PAT_1265 PAT_1267 PAT_1269 PAT_1273 PAT_1274 PAT_1275 PAT_1276 PAT_1277 PAT_1278 PAT_128 PAT_1280 PAT_1282 PAT_1284 PAT_1286 PAT_1288 PAT_1294 PAT_1296 PAT_1297 PAT_1298 PAT_1299 PAT_13 PAT_1300 PAT_1301 PAT_1303 PAT_1304 PAT_1305 PAT_1306 PAT_1307 PAT_1308 PAT_1309 PAT_131 PAT_1310 PAT_1312 PAT_1313 PAT_1314 PAT_1315 PAT_1316 PAT_1317 PAT_132 PAT_1320 PAT_1322 PAT_1324 PAT_1326 PAT_1329 PAT_1330 PAT_1331 PAT_1332 PAT_1333 PAT_1334 PAT_1335 PAT_134 PAT_1340 PAT_1341 PAT_1343 PAT_1344 PAT_1345 PAT_1347 PAT_1349 PAT_135 PAT_1350 PAT_1351 PAT_136 PAT_1364 PAT_1365 PAT_1367 PAT_1369 PAT_1370 PAT_1371 PAT_1373 PAT_1374 PAT_1376 PAT_1377 PAT_1379 PAT_138 PAT_1381 PAT_1385 PAT_1388 PAT_139 PAT_1390 PAT_1391 PAT_1392 PAT_1393 PAT_1396 PAT_1397 PAT_1399 PAT_14 PAT_1400 PAT_1401 PAT_1402 PAT_1403 PAT_1404 PAT_1405 PAT_1406 PAT_1407 PAT_1408 PAT_141 PAT_1410 PAT_1411 PAT_1412 PAT_1414 PAT_1415 PAT_1418 PAT_142 PAT_1420 PAT_1421 PAT_1423 PAT_1427 PAT_1428 PAT_1429 PAT_143 PAT_1431 PAT_1432 PAT_1433 PAT_1439 PAT_1441 PAT_1443 PAT_1448 PAT_1449 PAT_145 PAT_1450 PAT_1451 PAT_1452 PAT_1453 PAT_1455 PAT_146 PAT_1460 PAT_1461 PAT_1464 PAT_1466 PAT_1468 PAT_1469 PAT_147 PAT_1472 PAT_1475 PAT_1476 PAT_1477 PAT_1479 PAT_148 PAT_1480 PAT_1481 PAT_1482 PAT_1483 PAT_1484 PAT_1486 PAT_149 PAT_1491 PAT_1492 PAT_1494 PAT_1495 PAT_1497 PAT_1498 PAT_15 PAT_150 PAT_1503 PAT_1505 PAT_1506 PAT_1509 PAT_151 PAT_1513 PAT_1514 PAT_1516 PAT_152 PAT_1520 PAT_1521 PAT_1526 PAT_1527 PAT_1528 PAT_1529 PAT_153 PAT_1531 PAT_1534 PAT_1535 PAT_1536 PAT_1538 PAT_154 PAT_1540 PAT_1543 PAT_1545 PAT_1546 PAT_1547 PAT_1549 PAT_155 PAT_1550 PAT_1551 PAT_1552 PAT_1554 PAT_1555 PAT_1557 PAT_156 PAT_1563 PAT_1565 PAT_1566 PAT_1568 PAT_1569 PAT_1570 PAT_1571 PAT_1572 PAT_1573 PAT_1575 PAT_1577 PAT_158 PAT_1581 PAT_1582 PAT_1583 PAT_1584 PAT_1585 PAT_1586 PAT_1587 PAT_1588 PAT_159 PAT_1591 PAT_1593 PAT_1594 PAT_1596 PAT_1597 PAT_16 PAT_160 PAT_1600 PAT_1603 PAT_1605 PAT_1608 PAT_161 PAT_1611 PAT_1613 PAT_1614 PAT_1615 PAT_1618 PAT_1619 PAT_162 PAT_1620 PAT_1624 PAT_1626 PAT_163 PAT_1631 PAT_1633 PAT_1636 PAT_1638 PAT_1639 PAT_164 PAT_1641 PAT_1648 PAT_165 PAT_1650 PAT_1651 PAT_1652 PAT_1653 PAT_1655 PAT_1657 PAT_1658 PAT_166 PAT_1661 PAT_1665 PAT_1666 PAT_167 PAT_1670 PAT_1671 PAT_1673 PAT_168 PAT_1680 PAT_1682 PAT_1688 PAT_1689 PAT_169 PAT_1690 PAT_1693 PAT_1694 PAT_1696 PAT_1698 PAT_1699 PAT_170 PAT_1701 PAT_1702 PAT_1704 PAT_1705 PAT_1706 PAT_1707 PAT_1708 PAT_1709 PAT_171 PAT_1710 PAT_1712 PAT_1713 PAT_1714 PAT_1715 PAT_1718 PAT_1719 PAT_172 PAT_1720 PAT_1721 PAT_1722 PAT_1723 PAT_1725 PAT_1726 PAT_1727 PAT_1728 PAT_1729 PAT_173 PAT_1730 PAT_1731 PAT_1733 PAT_1734 PAT_1735 PAT_1736 PAT_1738 PAT_1739 PAT_1740 PAT_1741 PAT_1746 PAT_1749 PAT_1753 PAT_1754 PAT_1755 PAT_1757 PAT_176 PAT_1760 PAT_1761 PAT_1762 PAT_1764 PAT_1765 PAT_1767 PAT_1769 PAT_177 PAT_1770 PAT_1772 PAT_1774 PAT_1777 PAT_178 PAT_1780 PAT_1783 PAT_1784 PAT_1786 PAT_1787 PAT_179 PAT_1790 PAT_1794 PAT_1798 PAT_1799 PAT_180 PAT_1800 PAT_1801 PAT_1803 PAT_1804 PAT_1805 PAT_1807 PAT_181 PAT_1810 PAT_1811 PAT_1812 PAT_1813 PAT_1814 PAT_1818 PAT_1819 PAT_1821 PAT_1822 PAT_1826 PAT_183 PAT_1832 PAT_1833 PAT_1837 PAT_1838 PAT_184 PAT_1840 PAT_1842 PAT_1844 PAT_1846 PAT_1849 PAT_185 PAT_1850 PAT_1854 PAT_1855 PAT_186 PAT_1861 PAT_1866 PAT_1869 PAT_187 PAT_1871 PAT_1874 PAT_1875 PAT_188 PAT_1881 PAT_1882 PAT_1884 PAT_1892 PAT_1893 PAT_1899 PAT_190 PAT_1902 PAT_1903 PAT_1904 PAT_1906 PAT_1907 PAT_191 PAT_1913 PAT_1914 PAT_1918 PAT_192 PAT_1922 PAT_1926 PAT_1928 PAT_193 PAT_1931 PAT_1933 PAT_1934 PAT_1937 PAT_194 PAT_1940 PAT_1942 PAT_1944 PAT_1945 PAT_1946 PAT_1947 PAT_1950 PAT_1951 PAT_1955 PAT_1956 PAT_196 PAT_1960 PAT_1967 PAT_1969 PAT_197 PAT_1971 PAT_1975 PAT_1976 PAT_1978 PAT_198 PAT_1980 PAT_1981 PAT_1983 PAT_1984 PAT_1988 PAT_1989 PAT_1993 PAT_1995 PAT_1998 PAT_20 PAT_200 PAT_2003 PAT_2006 PAT_2008 PAT_2009 PAT_201 PAT_2010 PAT_2011 PAT_2013 PAT_2016 PAT_2017 PAT_2018 PAT_202 PAT_2020 PAT_2021 PAT_2022 PAT_2024 PAT_2025 PAT_2026 PAT_2030 PAT_2034 PAT_2036 PAT_2039 PAT_204 PAT_2041 PAT_2042 PAT_2043 PAT_2046 PAT_2048 PAT_2049 PAT_205 PAT_2050 PAT_2051 PAT_2053 PAT_2056 PAT_206 PAT_2061 PAT_2062 PAT_2065 PAT_2066 PAT_2068 PAT_207 PAT_2070 PAT_2071 PAT_2076 PAT_2077 PAT_2079 PAT_208 PAT_2080 PAT_2081 PAT_2082 PAT_2085 PAT_2088 PAT_2089 PAT_2090 PAT_2092 PAT_2093 PAT_2097 PAT_2098 PAT_2099 PAT_21 PAT_210 PAT_2102 PAT_2103 PAT_2105 PAT_2106 PAT_2107 PAT_2108 PAT_2109 PAT_211 PAT_2113 PAT_2114 PAT_2115 PAT_2116 PAT_2119 PAT_212 PAT_2122 PAT_2123 PAT_2124 PAT_2125 PAT_2126 PAT_2127 PAT_2128 PAT_2129 PAT_213 PAT_2131 PAT_214 PAT_2140 PAT_2142 PAT_2143 PAT_2144 PAT_215 PAT_2150 PAT_2151 PAT_2152 PAT_2153 PAT_2154 PAT_2155 PAT_2157 PAT_2159 PAT_216 PAT_2160 PAT_2161 PAT_2162 PAT_217 PAT_219 PAT_220 PAT_221 PAT_223 PAT_224 PAT_225 PAT_227 PAT_228 PAT_229 PAT_230 PAT_233 PAT_235 PAT_236 PAT_237 PAT_238 PAT_240 PAT_241 PAT_242 PAT_243 PAT_244 PAT_245 PAT_246 PAT_247 PAT_248 PAT_249 PAT_251 PAT_252 PAT_253 PAT_255 PAT_256 PAT_257 PAT_258 PAT_259 PAT_26 PAT_260 PAT_261 PAT_262 PAT_263 PAT_264 PAT_265 PAT_267 PAT_268 PAT_269 PAT_27 PAT_270 PAT_271 PAT_272 PAT_273 PAT_274 PAT_275 PAT_276 PAT_277 PAT_279 PAT_280 PAT_281 PAT_282 PAT_286 PAT_287 PAT_288 PAT_289 PAT_29 PAT_290 PAT_291 PAT_294 PAT_295 PAT_296 PAT_297 PAT_299 PAT_30 PAT_300 PAT_301 PAT_302 PAT_303 PAT_304 PAT_305 PAT_306 PAT_307 PAT_308 PAT_309 PAT_31 PAT_311 PAT_312 PAT_313 PAT_314 PAT_315 PAT_316 PAT_317 PAT_318 PAT_319 PAT_32 PAT_320 PAT_321 PAT_323 PAT_324 PAT_325 PAT_326 PAT_328 PAT_330 PAT_333 PAT_334 PAT_336 PAT_337 PAT_338 PAT_34 PAT_340 PAT_341 PAT_342 PAT_343 PAT_344 PAT_345 PAT_346 PAT_349 PAT_35 PAT_351 PAT_352 PAT_354 PAT_355 PAT_356 PAT_357 PAT_358 PAT_359 PAT_36 PAT_360 PAT_361 PAT_362 PAT_363 PAT_364 PAT_365 PAT_366 PAT_367 PAT_368 PAT_369 PAT_370 PAT_372 PAT_373 PAT_374 PAT_375 PAT_377 PAT_378 PAT_379 PAT_38 PAT_380 PAT_381 PAT_382 PAT_383 PAT_384 PAT_385 PAT_386 PAT_387 PAT_388 PAT_389 PAT_39 PAT_390 PAT_392 PAT_393 PAT_394 PAT_395 PAT_396 PAT_397 PAT_398 PAT_40 PAT_400 PAT_401 PAT_402 PAT_403 PAT_404 PAT_406 PAT_407 PAT_408 PAT_409 PAT_41 PAT_411 PAT_412 PAT_413 PAT_414 PAT_416 PAT_417 PAT_419 PAT_42 PAT_420 PAT_422 PAT_423 PAT_425 PAT_426 PAT_428 PAT_43 PAT_430 PAT_431 PAT_432 PAT_433 PAT_435 PAT_437 PAT_439 PAT_44 PAT_441 PAT_442 PAT_443 PAT_445 PAT_447 PAT_448 PAT_45 PAT_451 PAT_452 PAT_453 PAT_454 PAT_455 PAT_456 PAT_457 PAT_458 PAT_459 PAT_46 PAT_460 PAT_461 PAT_462 PAT_463 PAT_464 PAT_465 PAT_466 PAT_467 PAT_468 PAT_470 PAT_471 PAT_472 PAT_473 PAT_474 PAT_475 PAT_477 PAT_478 PAT_479 PAT_48 PAT_480 PAT_481 PAT_482 PAT_483 PAT_484 PAT_485 PAT_486 PAT_487 PAT_488 PAT_489 PAT_49 PAT_490 PAT_491 PAT_492 PAT_493 PAT_494 PAT_495 PAT_497 PAT_498 PAT_499 PAT_50 PAT_500 PAT_503 PAT_504 PAT_505 PAT_506 PAT_507 PAT_51 PAT_510 PAT_512 PAT_513 PAT_514 PAT_516 PAT_517 PAT_519 PAT_520 PAT_521 PAT_522 PAT_523 PAT_524 PAT_526 PAT_527 PAT_528 PAT_529 PAT_53 PAT_530 PAT_531 PAT_532 PAT_534 PAT_535 PAT_536 PAT_537 PAT_539 PAT_54 PAT_540 PAT_541 PAT_544 PAT_545 PAT_547 PAT_549 PAT_55 PAT_550 PAT_551 PAT_553 PAT_554 PAT_557 PAT_558 PAT_559 PAT_56 PAT_561 PAT_562 PAT_563 PAT_564 PAT_565 PAT_566 PAT_567 PAT_568 PAT_57 PAT_570 PAT_571 PAT_572 PAT_573 PAT_574 PAT_575 PAT_576 PAT_577 PAT_579 PAT_58 PAT_580 PAT_581 PAT_582 PAT_583 PAT_585 PAT_587 PAT_59 PAT_590 PAT_591 PAT_593 PAT_595 PAT_596 PAT_597 PAT_598 PAT_599 PAT_600 PAT_601 PAT_604 PAT_605 PAT_609 PAT_61 PAT_610 PAT_611 PAT_612 PAT_613 PAT_614 PAT_615 PAT_616 PAT_618 PAT_619 PAT_62 PAT_620 PAT_621 PAT_622 PAT_624 PAT_625 PAT_626 PAT_627 PAT_628 PAT_629 PAT_63 PAT_630 PAT_631 PAT_632 PAT_633 PAT_636 PAT_637 PAT_638 PAT_639 PAT_640 PAT_641 PAT_645 PAT_646 PAT_649 PAT_65 PAT_650 PAT_651 PAT_652 PAT_653 PAT_654 PAT_655 PAT_656 PAT_657 PAT_658 PAT_660 PAT_662 PAT_663 PAT_664 PAT_665 PAT_666 PAT_667 PAT_668 PAT_669 PAT_67 PAT_672 PAT_673 PAT_674 PAT_677 PAT_678 PAT_679 PAT_68 PAT_680 PAT_681 PAT_682 PAT_683 PAT_684 PAT_686 PAT_687 PAT_688 PAT_689 PAT_69 PAT_690 PAT_691 PAT_692 PAT_693 PAT_695 PAT_697 PAT_698 PAT_699 PAT_70 PAT_701 PAT_703 PAT_704 PAT_705 PAT_707 PAT_708 PAT_709 PAT_71 PAT_710 PAT_711 PAT_712 PAT_713 PAT_714 PAT_715 PAT_716 PAT_717 PAT_718 PAT_719 PAT_72 PAT_720 PAT_721 PAT_722 PAT_723 PAT_724 PAT_726 PAT_727 PAT_728 PAT_729 PAT_73 PAT_730 PAT_731 PAT_734 PAT_735 PAT_736 PAT_737 PAT_738 PAT_739 PAT_74 PAT_741 PAT_742 PAT_744 PAT_745 PAT_746 PAT_747 PAT_749 PAT_75 PAT_751 PAT_752 PAT_753 PAT_754 PAT_755 PAT_756 PAT_757 PAT_758 PAT_759 PAT_76 PAT_760 PAT_761 PAT_762 PAT_763 PAT_764 PAT_766 PAT_767 PAT_768 PAT_770 PAT_771 PAT_773 PAT_774 PAT_775 PAT_776 PAT_778 PAT_779 PAT_78 PAT_780 PAT_781 PAT_782 PAT_785 PAT_786 PAT_787 PAT_788 PAT_789 PAT_79 PAT_791 PAT_792 PAT_793 PAT_794 PAT_795 PAT_796 PAT_797 PAT_798 PAT_799 PAT_8 PAT_800 PAT_801 PAT_802 PAT_803 PAT_805 PAT_806 PAT_809 PAT_81 PAT_810 PAT_812 PAT_813 PAT_814 PAT_815 PAT_816 PAT_817 PAT_818 PAT_819 PAT_82 PAT_821 PAT_822 PAT_823 PAT_824 PAT_826 PAT_827 PAT_829 PAT_83 PAT_830 PAT_831 PAT_832 PAT_833 PAT_834 PAT_835 PAT_837 PAT_838 PAT_839 PAT_84 PAT_840 PAT_841 PAT_842 PAT_844 PAT_845 PAT_846 PAT_847 PAT_849 PAT_85 PAT_850 PAT_851 PAT_852 PAT_853 PAT_854 PAT_856 PAT_857 PAT_858 PAT_859 PAT_86 PAT_860 PAT_861 PAT_862 PAT_864 PAT_866 PAT_867 PAT_868 PAT_87 PAT_872 PAT_873 PAT_874 PAT_875 PAT_876 PAT_877 PAT_878 PAT_879 PAT_88 PAT_880 PAT_881 PAT_882 PAT_883 PAT_884 PAT_885 PAT_886 PAT_887 PAT_888 PAT_889 PAT_89 PAT_890 PAT_891 PAT_892 PAT_893 PAT_894 PAT_895 PAT_896 PAT_897 PAT_898 PAT_899 PAT_9 PAT_90 PAT_900 PAT_901 PAT_902 PAT_903 PAT_904 PAT_905 PAT_906 PAT_908 PAT_91 PAT_911 PAT_912 PAT_913 PAT_914 PAT_915 PAT_917 PAT_918 PAT_919 PAT_92 PAT_920 PAT_921 PAT_923 PAT_924 PAT_926 PAT_927 PAT_928 PAT_93 PAT_930 PAT_931 PAT_933 PAT_934 PAT_935 PAT_936 PAT_937 PAT_938 PAT_939 PAT_940 PAT_942 PAT_943 PAT_944 PAT_945 PAT_946 PAT_947 PAT_948 PAT_949 PAT_950 PAT_951 PAT_952 PAT_953 PAT_954 PAT_955 PAT_957 PAT_958 PAT_959 PAT_96 PAT_960 PAT_961 PAT_962 PAT_963 PAT_964 PAT_966 PAT_967 PAT_968 PAT_97 PAT_970 PAT_971 PAT_972 PAT_973 PAT_974 PAT_975 PAT_976 PAT_978 PAT_98 PAT_980 PAT_981 PAT_982 PAT_983 PAT_985 PAT_986 PAT_987 PAT_988 PAT_989 PAT_99 PAT_990 PAT_992 PAT_993 PAT_994 PAT_995 PAT_996 PAT_997 PAT_998 PAT_999'''.split(), map(int, '51451034165523230144602153424465165210434502613416165602505634330121453034560400212514632426332231435602523120214065452356002141060261310564123556001423354610351142606644101420634331501456502162035521342641233460214344520526612514365563042104553625306421434524556503661256102640133445640101213304536012603263256013535164044122252356641031162445360005312401626132544443664603554012016632042645361352213231055456034666112344350065600211340123345603445212242560334156051102123642052612430651462543012323614020404352435106020631550613464515560023150165224320124536012355614250216322043540643051106234514040260516350646261345316200245144435061566213354525540061034213355206514126623104060353042433031514601455616206124350122004053460361250132135431616260343634500152612563405430122532260463311042625600511231042663453531646016240135456060603151035202461035162421331032405526346241560310134256402212242345605145062634255032116515354255043003526302166013664202611143344025230351444625466524140641315506450233516052366451106125631040221331245202533160145305640235314603112360454466103425455240123640501213425131626250236314403021566542116563130265465011234560405241234034463306226611550201342536320144120302465565266213330145010235426631545501652264566003116204625325616025401132413344062530006314052632532416013131426435026131456620102350340611246556512031444560440122535363452501')))
fold = pad['patient_id'].map(FOLD_OF).to_numpy(int)
pad['split'] = np.select([fold == 0, fold == 1], ['test', 'val'], 'train')
assert not set(pad[pad.split == 'test'].patient_id) & set(pad[pad.split != 'test'].patient_id)
print(pd.crosstab(pad['label'], pad['split']))

def map_milk(cls, full):
    full = str(full)
    if cls == 'BCC': return 'BCC'
    if cls == 'MEL': return 'MEL'
    if cls == 'NV': return 'NEV'
    if cls == 'SCCKA': return 'SCC'
    if cls == 'AKIEC': return 'SCC' if ('Bowen' in full or 'in situ' in full) else 'ACK'
    if cls == 'BKL': return 'SEK' if full.startswith('Seborrheic') else None
    return None

milk = pd.DataFrame(columns=['path', 'label']); milk_test = milk.copy()
if USE_MILK:
    gt = pd.read_csv(milk_dir / 'training_gt.csv')
    gt['cls'] = gt.drop(columns='lesion_id').idxmax(axis=1)
    inp = pd.read_csv(milk_dir / 'training_input.csv')
    inp = inp[inp['image_type'].str.startswith('clinical')]          # close-ups only, no dermoscopy
    supp = pd.read_csv(milk_dir / 'training_supp.csv')[['isic_id', 'diagnosis_full']]
    milk = inp.merge(gt[['lesion_id', 'cls']], on='lesion_id').merge(supp, on='isic_id', how='left')
    milk['label'] = [map_milk(c, f) for c, f in zip(milk['cls'], milk['diagnosis_full'])]
    milk = milk.dropna(subset=['label'])
    milk['path'] = [str(milk_dir / 'images' / f'{i}.jpg') for i in milk['isic_id']]
    milk = milk[milk['path'].map(os.path.exists)].reset_index(drop=True)
    milk_test = milk.groupby('label').sample(frac=0.2, random_state=SEED)      # held back: a test on photos from another source
    milk = milk.drop(milk_test.index).reset_index(drop=True); milk_test = milk_test.reset_index(drop=True)
    print('\\nMILK10k close-ups for training:', len(milk), '| held back for testing:', len(milk_test)); print(milk['label'].value_counts())"""),
("md", "## 2. Image branch: ResNet18"),
("code", """import torch, torch.nn as nn, torchvision
from torchvision import transforms as T
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
DEVICE = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
torch.manual_seed(SEED)
print('device:', DEVICE)

def load_square(path, size=256):
    im = Image.open(path).convert('RGB'); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BILINEAR))

paths = list(pad['path']) + list(milk['path']) + list(milk_test['path'])
with ThreadPoolExecutor(8) as ex:
    CACHE = dict(zip(paths, ex.map(load_square, paths)))
print('cached', len(CACHE), 'images')

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])
eval_tf = T.Compose([T.Resize(IMG), T.ToTensor(), T.Normalize(MEAN, STD)])

class Lesions(torch.utils.data.Dataset):
    def __init__(self, paths, labels, tf):
        self.p, self.y, self.tf = list(paths), [CLASSES.index(l) for l in labels], tf
    def __len__(self):
        return len(self.p)
    def __getitem__(self, i):
        return self.tf(Image.fromarray(CACHE[self.p[i]])), self.y[i]"""),
("code", """from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, recall_score, confusion_matrix

def make_cnn():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(512, len(CLASSES))
    return m.to(DEVICE)

@torch.no_grad()
def predict(model, paths, embed=False):
    model.eval()
    paths = list(paths)
    dl = torch.utils.data.DataLoader(Lesions(paths, ['BCC'] * len(paths), eval_tf), batch_size=BATCH, num_workers=NUM_WORKERS)
    body = nn.Sequential(*list(model.children())[:-1])
    probs, feats = [], []
    for x, _ in dl:
        f = body(x.to(DEVICE)).flatten(1)
        probs.append(torch.softmax(model.fc(f), 1).cpu()); feats.append(f.cpu())
    P, F = torch.cat(probs).numpy(), torch.cat(feats).numpy()
    return (P, F) if embed else P

def train_cnn(train_df, val_df, epochs=EPOCHS, tag='cnn'):
    model = make_cnn()
    counts = train_df['label'].value_counts().reindex(CLASSES).fillna(0).values
    w = torch.tensor(len(train_df) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    body_params = [p for n, p in model.named_parameters() if not n.startswith('fc.')]
    opt = torch.optim.AdamW([{'params': body_params, 'lr': 1e-4}, {'params': model.fc.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(Lesions(train_df['path'], train_df['label'], train_tf), batch_size=BATCH,
                                     shuffle=True, num_workers=NUM_WORKERS)
    yv = np.array([CLASSES.index(l) for l in val_df['label']]); mal = [CLASSES.index(c) for c in MALIGNANT]
    cancer = np.isin(yv, mal); best, best_state = -1.0, None
    for ep in range(epochs):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        P = predict(model, val_df['path']); bacc = balanced_accuracy_score(yv, P.argmax(1))
        # Keep the epoch with the best cancer-vs-not AUC. Balanced accuracy over six classes is unstable here: validation has
        # only 4 melanoma photos, and in runs 1 and 2 they alone made epoch 4 look best (0.74 against about 0.60).
        auc = roc_auc_score(cancer, P[:, mal].sum(1)) if cancer.any() and not cancer.all() else 0.0
        print(f'[{tag}] epoch {ep + 1}/{epochs}  loss {tot / len(train_df):.3f}  val cancer AUC {auc:.3f}  balanced acc {bacc:.3f}  ({time.time() - t0:.0f}s)')
        if auc > best:
            best, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model"""),
("code", """pad_tr, pad_va, pad_te = (pad[pad.split == s].reset_index(drop=True) for s in ['train', 'val', 'test'])
img_train = pd.concat([pad_tr[['path', 'label']], milk[['path', 'label']]], ignore_index=True)
print('image-branch training photos:', len(img_train), '| PAD validation:', len(pad_va), '| PAD test:', len(pad_te))
cnn = train_cnn(img_train, pad_va)
P_cnn_va, E_va = predict(cnn, pad_va['path'], embed=True)
P_cnn_te, E_te = predict(cnn, pad_te['path'], embed=True)
P_cnn_tr, E_tr = predict(cnn, pad_tr['path'], embed=True)   # in-sample embeddings unless CROSS_FIT
if len(milk_test):   # photo model on MILK10k spots it never trained on: how it copes with photos from another source
    Pm, ym = predict(cnn, milk_test['path']), np.array([CLASSES.index(l) for l in milk_test['label']]); mal = [CLASSES.index(c) for c in MALIGNANT]
    cancer = np.isin(ym, mal); print(f'photo model on {len(ym)} held-back MILK10k spots: cancer AUC', round(roc_auc_score(cancer, Pm[:, mal].sum(1)), 3) if cancer.any() and not cancer.all() else 'n/a')

if CROSS_FIT:   # out-of-fold embeddings so the SVM is trained on features the CNN has not memorised
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for k, (a, b) in enumerate(inner.split(pad_tr, pad_tr['label'], pad_tr['patient_id'])):
        tr_k = pd.concat([pad_tr.iloc[a][['path', 'label']], milk[['path', 'label']]], ignore_index=True)
        m_k = train_cnn(tr_k, pad_va, tag=f'cnn-fold{k + 1}')
        P_cnn_tr[b], E_tr[b] = predict(m_k, pad_tr.iloc[b]['path'], embed=True)"""),
("md", """## 3. Questionnaire branch: Random Forest

**Feature choice matters.** In PAD-UFES-20, 804 rows (35 %) are missing a whole block of 11 history fields, and none of them is a cancer.
A model allowed to see that block learns "history missing → benign", which will not hold in practice. `biopsed` leaks the label outright.
So the main Random Forest uses only fields that are always recorded (age, body site, six symptom answers).
The extended model is trained only to show the size of the leakage effect."""),
("code", """from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV
SYM = ['itch', 'grew', 'hurt', 'changed', 'bleed', 'elevation']                            # always recorded
HIST = ['gender', 'smoke', 'drink', 'pesticide', 'skin_cancer_history', 'cancer_history']  # missing together in 35% of rows
NUM_HIST = ['fitspatrick', 'diameter_1', 'diameter_2']
EXCLUDED = ['biopsed', 'patient_id', 'lesion_id', 'img_id', 'background_father', 'background_mother',
            'has_piped_water', 'has_sewage_system']   # label leakage, identifiers, Brazil-specific
REGIONS = sorted(pad['region'].dropna().unique())

def tab_features(df, extended=False):
    X = pd.DataFrame({'age': df['age'].astype(float)}, index=df.index)
    for r in REGIONS:
        X[f'region={r}'] = (df['region'] == r).astype(float)
    for c in SYM:
        v = df[c].astype(str)
        X[f'{c}=yes'] = (v == 'True').astype(float)
        X[f'{c}=unknown'] = (v == 'UNK').astype(float)
    if extended:
        for c in HIST:
            v = df[c].astype(str)
            for val in sorted(set(pad[c].dropna().astype(str))):
                X[f'{c}={val}'] = (v == val).astype(float)
        for c in NUM_HIST:
            X[c] = df[c].fillna(-1).astype(float)
    return X

def full_proba(model, X):
    P = np.zeros((len(X), len(CLASSES)))
    P[:, model.classes_] = model.predict_proba(X)
    return P

y_tr, y_va, y_te = (np.array([CLASSES.index(l) for l in d['label']]) for d in (pad_tr, pad_va, pad_te))

def fit_rf(Xtr):
    grid = GridSearchCV(RandomForestClassifier(n_estimators=200 if SMOKE else 500, class_weight='balanced_subsample',
                                               max_features='sqrt', random_state=SEED, n_jobs=-1),
                        {'max_depth': [None, 12], 'min_samples_leaf': [1, 3]}, scoring='balanced_accuracy',
                        cv=GroupKFold(n_splits=3 if SMOKE else 5), n_jobs=-1)
    grid.fit(Xtr, y_tr, groups=pad_tr['patient_id'])
    print('RF best params:', grid.best_params_, '| CV balanced acc', round(grid.best_score_, 3))
    return grid.best_estimator_

Xs_tr, Xs_va, Xs_te = (tab_features(d) for d in (pad_tr, pad_va, pad_te))
rf = fit_rf(Xs_tr)
P_rf_va, P_rf_te = full_proba(rf, Xs_va), full_proba(rf, Xs_te)

imp = pd.Series(rf.feature_importances_, index=Xs_tr.columns)
print('\\nMost important questionnaire fields:')
print(imp.groupby(lambda c: c.split('=')[0]).sum().sort_values(ascending=False).head(8).round(3))

# Leakage check: the extended model looks better, for the wrong reason.
Xe_tr, Xe_te = tab_features(pad_tr, True), tab_features(pad_te, True)
rf_ext = fit_rf(Xe_tr)
blank = pad_te['smoke'].isna().values
print(f'\\nTest photos with the history block missing: {blank.sum()}, of which malignant: '
      f'{pad_te.loc[blank, "label"].isin(MALIGNANT).sum()}')
print('Balanced accuracy, extended (leaky) RF:', round(balanced_accuracy_score(y_te, full_proba(rf_ext, Xe_te).argmax(1)), 3),
      '| safe RF:', round(balanced_accuracy_score(y_te, P_rf_te.argmax(1)), 3))"""),
("md", "## 4. Fusion branch: SVM on CNN embedding + questionnaire features"),
("code", """from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
s_img, s_tab = StandardScaler().fit(E_tr), StandardScaler().fit(Xs_tr)

def fuse(E, X):
    A, B = s_img.transform(E), s_tab.transform(X)
    if BALANCE_BLOCKS:
        A, B = A / np.sqrt(A.shape[1]), B / np.sqrt(B.shape[1])
    return np.hstack([A, B])

F_tr, F_va, F_te = fuse(E_tr, Xs_tr), fuse(E_va, Xs_va), fuse(E_te, Xs_te)
g0 = 1.0 / (F_tr.shape[1] * F_tr.var())
svm_grid = GridSearchCV(SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=SEED),
                        {'C': [1] if SMOKE else [0.1, 1, 10], 'gamma': [g0] if SMOKE else [g0 * 0.01, g0 * 0.03, g0 * 0.1, g0, g0 * 10]},
                        scoring='balanced_accuracy', cv=GroupKFold(n_splits=3 if SMOKE else 5), n_jobs=-1)
svm_grid.fit(F_tr, y_tr, groups=pad_tr['patient_id'])
svm = svm_grid.best_estimator_
print('SVM best params:', svm_grid.best_params_, '| CV balanced acc', round(svm_grid.best_score_, 3))
P_svm_va, P_svm_te = full_proba(svm, F_va), full_proba(svm, F_te)"""),
("md", """## 5. Results and triage layer

Metrics use **one photo per lesion** in the PAD test patients. The urgent threshold below comes from one validation group and is shown for comparison only: across six groups the same rule gave anything from 0.095 to 0.391. The app's cut-offs come from `models/choose_lines.py`, which pools the test patients of several trained models.
O1–O3 are the design targets: O1 at least 95% of cancers urgent, O2 at most 30% of harmless moles and keratoses urgent, O3 at most 20% of spots flagged for review."""),
("code", """import matplotlib.pyplot as plt
MAL_IDX = [CLASSES.index(c) for c in MALIGNANT]
LES = (~pad_te.duplicated(['patient_id', 'lesion_id'])).values   # one index photo per lesion
yL = y_te[LES]

def malignant_prob(P):
    return P[:, MAL_IDX].sum(1)

def summary(name, P, y):
    pred, mal = P.argmax(1), np.isin(y, MAL_IDX)
    row = {'branch': name, 'balanced_acc': balanced_accuracy_score(y, pred), 'macro_F1': f1_score(y, pred, average='macro'),
           'malignant_AUC': roc_auc_score(mal, malignant_prob(P)) if mal.any() and (~mal).any() else np.nan}
    rec = recall_score(y, pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
    row.update({f'recall_{c}': r for c, r in zip(CLASSES, rec)})
    return row

res = pd.DataFrame([summary('CNN (image)', P_cnn_te[LES], yL),
                    summary('Random Forest (questionnaire)', P_rf_te[LES], yL),
                    summary('SVM (fused)', P_svm_te[LES], yL)]).set_index('branch').round(3)
print(f'Test lesions: {LES.sum()}  (MEL: {(yL == CLASSES.index("MEL")).sum()})')
print(res.T)
res.to_csv(Path(OUT) / 'results_test.csv')

def pick_threshold(P, y, target=0.95):
    m, mal = malignant_prob(P), np.isin(y, MAL_IDX)
    if not mal.any():
        return 0.5
    for t in np.sort(np.unique(m))[::-1]:
        if (m[mal] >= t).mean() >= target:
            return float(t)
    return float(m.min())

t_urgent = pick_threshold(P_svm_va, y_va)
urgent = malignant_prob(P_svm_te[LES]) >= t_urgent
mal, benign = np.isin(yL, MAL_IDX), np.isin(yL, [CLASSES.index('NEV'), CLASSES.index('SEK')])
disagree = P_cnn_te[LES].argmax(1) != P_rf_te[LES].argmax(1)
top2 = np.sort(P_svm_te[LES], 1)[:, -2:]
flagged = disagree | (top2[:, 1] < 0.5) | (top2[:, 1] - top2[:, 0] < 0.15)
tri = {'urgent_threshold': t_urgent,
       'O1_malignant_sensitivity': float(urgent[mal].mean()) if mal.any() else None,
       'O2_benign_NEV_SEK_urgent': float(urgent[benign].mean()) if benign.any() else None,
       'O3_flag_rate': float(flagged.mean())}
for c in MALIGNANT:
    k = yL == CLASSES.index(c)
    tri[f'urgent_rate_{c}'] = float(urgent[k].mean()) if k.any() else None
print(json.dumps(tri, indent=2))
json.dump(tri, open(Path(OUT) / 'triage_test.json', 'w'), indent=2)

cm = confusion_matrix(yL, P_svm_te[LES].argmax(1), labels=list(range(len(CLASSES))))
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(len(CLASSES)), CLASSES); ax.set_yticks(range(len(CLASSES)), CLASSES)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=9, color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax.set_title('Fused SVM — PAD-UFES-20 test lesions')
fig.tight_layout(); fig.savefig(Path(OUT) / 'confusion_svm.png', dpi=200); plt.show()"""),
("md", "## 6. Grad-CAM example (where the image branch is looking)"),
("code", """def grad_cam(model, path):
    model.eval(); acts, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__('a', o))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__('g', go[0]))
    x = eval_tf(Image.fromarray(CACHE[path])).unsqueeze(0).to(DEVICE)
    out = model(x); c = out.argmax(1).item()
    model.zero_grad(); out[0, c].backward()
    h1.remove(); h2.remove()
    w = grads['g'].mean((2, 3), keepdim=True)
    cam = torch.relu((w * acts['a']).sum(1)).squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return c, np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)) / 255.0

ex = pad_te.loc[pad_te.label == 'MEL', 'path'].iloc[0] if (pad_te.label == 'MEL').any() else pad_te['path'].iloc[0]
c, cam = grad_cam(cnn, ex)
fig, axs = plt.subplots(1, 2, figsize=(7, 3.6))
axs[0].imshow(CACHE[ex]); axs[0].set_title('Photo')
axs[1].imshow(CACHE[ex]); axs[1].imshow(cam, cmap='jet', alpha=0.45); axs[1].set_title(f'Grad-CAM: predicted {CLASSES[c]}')
for a in axs: a.axis('off')
fig.tight_layout(); fig.savefig(Path(OUT) / 'gradcam_example.png', dpi=200); plt.show()"""),
("md", "## 7. Save the trained models"),
("code", """import joblib
torch.save(cnn.state_dict(), Path(OUT) / 'cnn_resnet18.pt')
joblib.dump({'rf': rf, 'svm': svm, 'scaler_img': s_img, 'scaler_tab': s_tab, 'tab_columns': list(Xs_tr.columns),
             'classes': CLASSES, 'urgent_threshold': t_urgent}, Path(OUT) / 'rf_svm.joblib')
print('saved to', OUT)"""),
("md", """### Reading the results
- These are results on one public dataset from Brazil. They show the pipeline works; they do not show clinical performance in Australia.
- MEL has few test lesions, so its recall is unstable. Report the count next to every melanoma figure.
- If you quote any number from this notebook, name both datasets and how the image branch was trained."""),
]


def to_lines(src):
    lines = src.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                   "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}},
      "cells": []}
for i, (kind, src) in enumerate(CELLS):
    cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": to_lines(src), "id": f"c{i:02d}"}
    if kind == "code":
        cell.update({"execution_count": None, "outputs": []})
    nb["cells"].append(cell)
(HERE / "SkinCancerSpotter_training.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
(HERE / "_smoke_run.py").write_text("\n\n".join(src for kind, src in CELLS if kind == "code").replace("plt.show()", "plt.close('all')"),
                                    encoding="utf-8")
print("wrote SkinCancerSpotter_training.ipynb and _smoke_run.py")
