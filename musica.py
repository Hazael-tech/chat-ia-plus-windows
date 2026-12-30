# Música y efectos del tráiler, hechos por programa: nadie puede reclamar los derechos de la música.
#   python3 musica.py <carpeta con los efectos en .wav a 48 kHz> <salida.wav>
# Versión 2: 51 s y mezclada para teléfonos. Un altavoz pequeño no da nada por debajo de unos 300 Hz: el ritmo y el bajo tienen que oírse también por encima.
# 120 golpes por minuto (medio segundo cada uno). Los cambios caen donde cambia la imagen: 8 el nombre, 16 la foto, 26 la página, 35 los golpes, 39,5 la lista, 46 el cierre.
import os, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR, DUR = 48000, 51.0
N, COLA = int(SR * DUR), SR * 4
azar = np.random.default_rng(20261229)
t_ = lambda d: np.arange(int(d * SR)) / SR
hz = lambda n: 440.0 * 2 ** ((n - 69) / 12)
ruido = lambda d: azar.standard_normal(int(d * SR))
def filtra(x, tipo, f, orden=2): return sosfilt(butter(orden, f, btype=tipo, fs=SR, output="sos"), x, axis=0)
def estante(x, f, db, k):
    # Sube o baja todo lo que está por encima (k=1) o por debajo (k=-1) de una frecuencia
    A = 10 ** (db / 40); w = 2 * np.pi * f / SR; c = np.cos(w); q = np.sqrt(2 * A) * np.sin(w)
    b = np.array([A * ((A + 1) + k * (A - 1) * c + q), -2 * k * A * ((A - 1) + k * (A + 1) * c), A * ((A + 1) + k * (A - 1) * c - q)])
    a = np.array([(A + 1) - k * (A - 1) * c + q, 2 * k * ((A - 1) - k * (A + 1) * c), (A + 1) - k * (A - 1) * c - q])
    return sosfilt(np.array([np.concatenate([b, a]) / a[0]]), x, axis=0)
def pista(): return np.zeros((N + COLA, 2))
def pon(b, x, t, g=1.0, lado=0.0):
    i = int(round(t * SR))
    if i < 0: x, i = x[-i:], 0
    n = min(len(x), len(b) - i)
    if n <= 0: return
    if x.ndim == 1:
        a = (lado + 1) * np.pi / 4
        b[i:i + n, 0] += x[:n] * g * np.cos(a) * 1.414; b[i:i + n, 1] += x[:n] * g * np.sin(a) * 1.414
    else: b[i:i + n] += x[:n] * g
def forma(n, sube, baja):
    e = np.ones(n); a, r = max(1, int(sube * SR)), max(1, int(baja * SR)); a, r = min(a, n), min(r, n)
    e[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2; e[-r:] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return e

# ── Instrumentos ──
def bombo(fuerte=1.0):
    # Además del golpe grave lleva un «toc» de madera a 210 Hz: es lo que se oye del bombo en un teléfono
    t = t_(.34); f = 50 + 120 * np.exp(-t / .028) + 230 * np.exp(-t / .006)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .1) + .42 * np.sin(2 * np.pi * 210 * t) * np.exp(-t / .028) + filtra(ruido(.34), "highpass", 2200) * np.exp(-t / .0045) * .38
    return np.tanh(2.1 * fuerte * x) * .9
def palma():
    t = t_(.34); e = sum((t >= d) * np.exp(-np.maximum(t - d, 0) / .006) for d in (0, .011, .022)) + (t >= .03) * np.exp(-np.maximum(t - .03, 0) / .085) * .75
    return filtra(ruido(.34), "bandpass", [950, 7200]) * e * .62
def plato(largo=.024): t = t_(largo * 7); return filtra(ruido(largo * 7), "bandpass", [5200, 14000], 2) * np.exp(-t / largo) * .8
def sierra(f, d, desafina=0.0, tope=6000, armonicos=16, fija=False):
    t, f = t_(d), f * 2 ** (desafina / 1200); x = np.zeros(len(t))
    for k in range(1, max(1, min(armonicos, int(tope / f))) + 1): x += np.sin(2 * np.pi * f * k * t + (0 if fija else azar.uniform(0, 6.283))) / k
    return x * .55
def bajo(n, d, g=1.0):
    # Fundamental contenida, una octava arriba y un ataque con dientes: así el bajo se sigue aunque el altavoz no dé graves
    t = t_(d); f = hz(n); diente = filtra(sierra(f, d, 0, 2600, 44, True), "lowpass", 1700) * (.4 + .6 * np.exp(-t / .08))
    return np.tanh(2.1 * (.62 * np.sin(2 * np.pi * f * t) + .42 * np.sin(4 * np.pi * f * t) + 1.05 * diente)) * forma(len(t), .004, min(.05, d / 2)) * np.exp(-t / .5) * g
def gota(n, d=.9, brillo=1.0):
    # Una cuerda de cristal: arranca brillante y se apaga redonda
    t = t_(d); f = hz(n); x = np.zeros(len(t))
    for k in range(1, 11):
        if f * k < 11000: x += np.sin(2 * np.pi * f * k * (1 + .00035 * k * k) * t) * np.exp(-t * (3.0 + 2.2 * k / brillo)) / k ** .95
    return x * forma(len(t), .0025, .06) * .6
def voz(n, d=.34, cae=.3):
    # La que canta la melodía: dos sierras un poco desafinadas que se cierran rápido
    t = t_(d); x = np.stack([sierra(hz(n), d, -7, 8000, 24) + .6 * sierra(hz(n), d, 4, 8000, 24), sierra(hz(n), d, 7, 8000, 24) + .6 * sierra(hz(n), d, -4, 8000, 24)], 1)
    m = np.exp(-t / .07)[:, None]; return (filtra(x, "lowpass", 5200) * m + filtra(x, "lowpass", 2100) * (1 - m)) * (forma(len(t), .004, .1) * np.exp(-t / cae))[:, None] * .5
def choque(d=1.6, cae=.3):
    # El platillo que marca los momentos grandes: es lo primero que se oye en un teléfono
    t = t_(d); x = np.stack([filtra(ruido(d), "bandpass", [2800, 12500]) for _ in (0, 1)], 1)
    return x * (np.exp(-t / cae) * .8 + np.exp(-t / .03) * .6)[:, None] * forma(len(t), .001, .2)[:, None] * .34
def colchon(notas, d, corte, sube=.16, baja=.3):
    izq, der = np.zeros(int(d * SR)), np.zeros(int(d * SR))
    for n in notas:
        for c in (-13, -3, 6): izq += sierra(hz(n), d, c, min(7000, corte * 2.6), 16)
        for c in (12, 4, -7): der += sierra(hz(n), d, c, min(7000, corte * 2.6), 16)
    x = np.stack([izq, der], 1) / len(notas)
    return filtra(x, "lowpass", corte) * forma(len(x), sube, baja)[:, None] * .5
def acorde_corto(notas, d=.24, corte=4200):
    x = colchon(notas, d, corte, .004, .09); return x * np.exp(-t_(d) / .13)[:, None] * 1.6

# ── Acordes: cuándo empieza cada uno ──
A = {"Am": ([57, 60, 64, 67, 71], 33), "F": ([53, 57, 60, 64, 67], 29), "G": ([55, 59, 62, 64, 67], 31), "C": ([55, 60, 64, 67, 74], 36)}
CANCION = [(0, "Am"), (4, "F"), (6, "G"), (8, "C"), (10, "Am"), (12, "F"), (14, "C"), (16, "G"), (18, "Am"), (20, "C"), (22, "F"), (24, "G"), (26, "C"), (28, "G"), (30, "Am"), (32, "F"), (34, "C"), (36, "G"), (38, "Am"), (40, "F"), (42, "C"), (43.5, "F"), (44.5, "G"), (46, "C")]
en = lambda t: A[[n for a, n in CANCION if a <= t + 1e-6][-1]]
golpes = lambda a, b, paso: np.arange(int(round(a / paso)), int(round(b / paso))) * paso
dentro = lambda t, *tramos: any(a - 1e-6 <= t < b - 1e-6 for a, b in tramos)

tambor, brillos, graves, gotas, colch, cortos = (pista() for _ in range(6))
BOMBOS = [*golpes(0, 6, .5), 6.5, 7.0, 8.0, 9.5, 9.75, *[t for t in golpes(10, 22, .5) if t != 15.5], *golpes(22, 24, .5), *golpes(24, 25.5, .25), *golpes(26, 35, .5), 27.75, 29.75, 31.75, 33.75, 35, 35.75, 36.5, 37.25, 38, 38.75, *golpes(39.5, 45.5, .5), 46.0]
for t in BOMBOS: pon(tambor, bombo(1.15 if dentro(t, (26, 35), (40, 43.5)) or t in (8.0, 46.0) else 1.0), t, .84 if t % .5 < 1e-6 else .56)
for t in golpes(0, 51, .5):
    if round(t * 2) % 2 == 1 and dentro(t, (4, 6), (10, 15.5), (16, 25), (26, 35), (39.5, 45)): pon(tambor, palma(), t, .5 if t < 6 else .86 if t < 26 else 1.0)
for i, t in enumerate(golpes(24.75, 25.75, .125)): pon(tambor, palma(), t, .28 + .07 * i)            # redoble antes de la página
for i, t in enumerate(golpes(45.0, 45.75, .125)): pon(tambor, palma(), t, .28 + .09 * i)             # y antes del cierre
for t in golpes(0, 51, .25):
    if round(t * 4) % 2 == 1 and dentro(t, (0, 6), (10, 15.5), (16, 25.5), (26, 35), (39.5, 45.5)): pon(brillos, plato(.05 if dentro(t, (26, 35), (40, 43.5)) else .028), t, .5 if t < 6 else .62 if t < 26 else .66, .12)
for i, t in enumerate(golpes(0, 51, .125)):
    if dentro(t, (2, 6), (10, 15.5), (16, 22), (26, 43.5)): pon(brillos, plato(.013), t, (.16, .3, .2, .36)[i % 4], (-.35, .35)[i % 2])

COMPAS = (0, 3, 6, 8, 11, 14)
for c in range(26):
    for paso in range(16):
        t = 2.0 * c + paso * .125; notas, raiz = en(t); orden = [notas[(j * 2 + j // 3) % 5] for j in range(16)]
        # Bajo
        if dentro(t, (0, 6), (10, 15.4), (16, 22)) and paso in COMPAS: pon(graves, bajo(raiz + (12 if paso in (3, 11) else 0), .27), t, .55 if t < 8 else .7)
        if dentro(t, (22, 25.75), (26, 35), (39.5, 45.5)) and paso % 2 == 0: pon(graves, bajo(raiz + (12 if paso % 4 == 2 else 0), .22), t, .66 if t < 26 else .78)
        # Cuerdas de cristal
        if dentro(t, (0, 5.9)) and paso in COMPAS + (13,): pon(gotas, gota(orden[paso] + 12, .7, 1.1), t, .62, (-.3, .3)[paso % 2])
        if dentro(t, (8.25, 10)) and paso % 4 == 2: pon(gotas, gota(orden[paso] + 24, 1.2, 1.2), t, .4, (-.5, .5)[paso // 4 % 2])
        if dentro(t, (10, 15.4), (16, 22)) and paso in COMPAS + (1, 13): pon(gotas, gota(orden[paso] + 12, .8, 1.2), t, .68, (-.35, .35)[paso % 2])
        if dentro(t, (22, 25.75)): pon(gotas, gota(orden[paso] + (12 if t < 24 else 24), .5, 1.2), t, .36 + .34 * (t - 22) / 4, (-.4, .4)[paso % 2])
        if dentro(t, (43.5, 45.75)): pon(gotas, gota(orden[paso] + (12 if t < 44.75 else 24), .5, 1.2), t, .4 + .12 * (t - 43.5), (-.4, .4)[paso % 2])
# Colchón
for t in (0, 2, 4): pon(colch, colchon(en(t)[0], 2.1, 1000), t, .55)
pon(colch, colchon(en(8)[0] + [79], 2.1, 3000, .02, .4), 8, 1.0)
for t in (10, 12, 14, 16, 18, 20): pon(colch, colchon(en(t)[0], 1.5 if t == 14 else 2.1, 1800), t, .74)
pon(colch, colchon(en(22)[0], 2.1, 2200), 22, .78); pon(colch, colchon(en(24)[0], 1.75, 3000, .1, .05), 24, .9)
for t in (26, 28, 30, 32): pon(colch, colchon(en(t)[0] + [en(t)[0][0] + 24], 2.1, 3400, .01), t, .92)
pon(colch, colchon(en(34)[0], 1.0, 3400, .01, .08), 34, .92); pon(colch, colchon(en(39.5)[0], .6, 3000, .02, .08), 39.5, .85)
for t, d in ((40, 2.1), (42, 1.6)): pon(colch, colchon(en(t)[0] + [en(t)[0][0] + 24], d, 3400, .01), t, .9)
pon(colch, colchon(en(43.5)[0], 1.1, 1900, .1, .1), 43.5, .85); pon(colch, colchon(en(44.5)[0], 1.3, 3000, .1, .05), 44.5, .98)
# Acordes cortos: a contratiempo cuando sale la página y en la lista, y en cada uno de los tres golpes
for t in [*golpes(26, 35, .5), *golpes(40, 43.5, .5)]: pon(cortos, acorde_corto([n + 12 for n in en(t)[0][1:]]), t + .25, .62)
for t in (35.0, 36.5, 38.0): pon(cortos, acorde_corto([n + 12 for n in en(t)[0]], .5, 5200), t, 1.3); pon(graves, bajo(en(t)[1] + 12, .6), t, .9)
for t in (35.75, 37.25, 38.75): pon(cortos, acorde_corto([n + 12 for n in en(t)[0]], .3, 3400), t, .8); pon(graves, bajo(en(t)[1] + 12, .4), t, .6)
pon(cortos, acorde_corto([n + 12 for n in A["G"][0]], .5, 4200), 6.5, 1.0)
# La melodía, solo en el momento grande
melodia = pista()
for c, m in {13: ((0, 76), (3, 79), (6, 81), (8, 79), (11, 76), (14, 74)), 14: ((0, 74), (3, 79), (6, 83), (8, 81), (11, 79), (14, 74)), 15: ((0, 72), (3, 76), (6, 81), (8, 79), (11, 76), (14, 72)), 16: ((0, 72), (3, 77), (6, 81), (8, 84), (11, 81), (14, 79)), 17: ((0, 76), (3, 79), (6, 84))}.items():
    for paso, n in m: t = 2.0 * c + paso * .125; pon(melodia, voz(n), t, .62); pon(gotas, gota(n, 1.0, 1.5), t, .55); pon(gotas, gota(n + 12, .7, 1.2), t, .24, .3)
# La lista de «Y además»: una nota más alta por cada cosa que aparece
for j, n in enumerate((72, 77, 81, 84, 88, 91)): t = 40.0 + j * .5; pon(melodia, voz(n, .42), t, .6 + .03 * j); pon(gotas, gota(n + 12, .9, 1.3), t, .34, (-.25, .25)[j % 2])
# Los golpes grandes: acorde brillante y platillo. Los tres del medio, más cortos y con palmada
for t, g in ((8.0, .62), (26.0, .5), (46.0, .72)):
    pon(brillos, choque(), t, 1.0)
    for n in en(t)[0]: pon(melodia, voz(n + 12, 1.5, .55), t, g * .62)
for t in (35.0, 36.5, 38.0):
    pon(brillos, choque(.7, .12), t, .8); pon(tambor, palma(), t, 1.0)
    for n in en(t)[0]: pon(melodia, voz(n + 12, .55, .2), t, .42)
for t in (35.75, 37.25, 38.75):
    pon(tambor, palma(), t, .7)
    for n in en(t)[0]: pon(melodia, voz(n + 12, .3, .12), t, .3)
# El cierre: un acorde largo y unas gotas que se apagan
pon(colch, colchon([48] + A["C"][0] + [79], 5.4, 3000, .012, 2.6), 46.0, 1.15); pon(graves, bajo(36, 2.4), 46.0, .95)
for j, n in enumerate((84, 79, 76, 74, 72, 79, 76, 72, 67)): pon(gotas, gota(n, 1.8, 1.2), 46.5 + j * .375, .56 * .87 ** j, (-.35, .35)[j % 2])

# ── Espacio: eco y sala ──
canta = gotas + melodia * .8
eco = np.zeros_like(canta)
for k in range(1, 5): d = int(.375 * k * SR); eco[d:] += canta[:-d][:, ::(-1 if k % 2 else 1)] * .34 ** k
gotas = gotas + eco
tt = t_(1.7); sala = filtra(filtra(azar.standard_normal((len(tt), 2)) * np.exp(-tt / .38)[:, None], "highpass", 380), "lowpass", 7000); sala /= np.sqrt((sala ** 2).sum(0))
manda = canta * .45 + colch * .24 + cortos * .5 + filtra(tambor, "highpass", 700) * .2
lejos = np.stack([fftconvolve(manda[:, i], sala[:, i])[:len(manda)] for i in (0, 1)], 1)
# El bombo aparta un poco lo demás, como respira la música de baile
aire = np.ones(N + COLA); reloj = np.arange(N + COLA) / SR
for b in BOMBOS: i = int(b * SR); d = reloj[i:i + SR // 2] - b; aire[i:i + SR // 2] = np.minimum(aire[i:i + SR // 2], 1 - .55 * np.exp(-d / .09))
aire = aire[:, None]
graves = estante(filtra(graves, "highpass", 45), 105, -5.0, -1)
tambor = estante(tambor, 90, -3.5, -1)
musica = tambor * .9 + brillos * .82 + graves * .56 * aire + gotas * .92 * (.5 + .5 * aire) + melodia * .95 * (.6 + .4 * aire) + colch * .6 * aire + cortos * .74 * (.5 + .5 * aire) + lejos * .4 * (.4 + .6 * aire)
musica = estante(estante(filtra(musica, "highpass", 38), 130, -2.5, -1), 3200, 2.5, 1)
# Cuánto pesa cada parte, medido como lo oiría un teléfono: la página es lo más fuerte, después la lista y los golpes
movil = lambda x: filtra(filtra(x, "highpass", 450), "lowpass", 12000)
db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
oido = movil(musica.mean(1)); parte = lambda a, b: db(oido[int(a * SR):int(b * SR)]); base = parte(10, 15.5)
PARTES = [(0, 6, -.5), (6, 8, -9), (8, 10, .5), (10, 16, 0), (16, 22, .5), (22, 26, 1.5), (26, 35, 3.5), (35, 39.5, 2.5), (39.5, 43.5, 3), (43.5, 46, 2.5), (46, 51, 2)]
curva = np.zeros(N + COLA)
for a, b, quiero in PARTES: cambio = float(np.clip(quiero - (parte(a, min(b, a + 2) if a == 46 else b) - base), -7, 7)); curva[int(a * SR):(N + COLA if b == 51 else int(b * SR))] = cambio; print(f"parte {a:>4}-{b:<4} se ajusta {cambio:+.1f} dB")
k = int(.03 * SR); curva = np.convolve(np.pad(curva, (k, k), mode="edge"), np.ones(k) / k, "same")[k:-k]
musica *= 10 ** (curva / 20)[:, None]
# Un hueco de silencio antes de los tres momentos grandes: lo que viene después pesa el doble
for a, b in ((7.62, 7.99), (25.78, 25.99), (45.8, 45.99)): i, j = int(a * SR), int(b * SR); musica[i:j] *= np.linspace(1, .12, j - i)[:, None]
musica = np.tanh(musica / np.abs(musica[:N]).max() * 2.0) / np.tanh(2.0)

# ── Efectos: cada uno con su causa en la pantalla ──
def lee(nombre):
    _, x = wavfile.read(os.path.join(sys.argv[1], nombre + ".wav")); x = x.astype(float) / 32768
    x = np.stack([x, x], 1) if x.ndim == 1 else x; m = np.abs(x).max() or 1; i = int(np.argmax(np.abs(x).max(1) > .32 * m))
    return x / m, i
HAY = {n: lee(n) for n in ("click", "click-soft", "key-press", "typing", "pop", "riser", "impact-bass-1", "impact-bass-2", "whoosh", "whoosh-short", "whoosh-cinematic")}
def tono(x, r): i = np.arange(0, len(x) - 1, r); b = i.astype(int); f = (i - b)[:, None]; return x[b] * (1 - f) + x[b + 1] * f
fx = pista(); lista = []
def suena(nombre, t, g=.5, r=1.0, corta=None, al_pico=False):
    lista.append((nombre, t))
    x, i = HAY[nombre]; i = int(np.argmax(np.abs(x).max(1))) if al_pico else i; x = tono(x, r) if r != 1 else x; i = int(i / r)
    if corta: x = x[:i + int(corta * SR)] * forma(len(x[:i + int(corta * SR)]), .001, .06)[:, None]
    pon(fx, x, t + 1 / 30 - i / SR, g)
def obturador():
    t = t_(.2); g = lambda d, c: (t >= d) * np.exp(-np.maximum(t - d, 0) / c); n = filtra(ruido(.2), "bandpass", [1300, 8200])
    return n * (g(0, .008) + .8 * g(.062, .012)) + np.sin(2 * np.pi * 190 * t) * g(0, .018) * .8
def cerrojo():
    t = t_(.3); g = lambda d, c: (t >= d) * np.exp(-np.maximum(t - d, 0) / c); n = filtra(ruido(.3), "bandpass", [700, 6500])
    return n * (g(0, .006) + .9 * g(.045, .02)) + np.sin(2 * np.pi * 165 * t) * g(.045, .05) * 1.1 + (np.sin(2 * np.pi * 2130 * t) + .6 * np.sin(2 * np.pi * 3270 * t)) * g(.045, .035) * .12
# 1 y 2 · la calculadora y el permiso
for i, t in enumerate((.5, 1.0, 1.5, 2.0, 2.5)): suena("key-press", t, (1.2, 1.9, 1.2, 1.9, 1.2)[i], (1.0, 1.08, .92, 1.05, .97)[i])
suena("whoosh-short", 3.55, .46); suena("click", 6.0, 1.0); suena("key-press", 6.5, 1.5, .82); suena("whoosh", 6.7, .42, .9); suena("whoosh", 7.86, .58, .8)
# 3 y 4 · el nombre, y las preguntas que caen una a una
suena("impact-bass-1", 8.0, .55); suena("typing", 10.42, .62, 1.0, .8); suena("click", 11.5, 1.35); suena("whoosh-short", 11.6, .36, 1.1)
for i in range(4): suena("pop", 14.0 + i * .25, .52, (.92, 1.0, 1.08, 1.17)[i])
# 5 · la foto y la voz
pon(fx, obturador(), 16.0 + 1 / 30, .5); pon(fx, obturador(), 17.0 + 1 / 30, .95); suena("whoosh-short", 17.36, .44, .92); suena("pop", 17.66, .5)
suena("click", 20.42, 1.15); suena("whoosh", 22.45, .52, 1.05)
# 6 · Code
suena("typing", 23.14, .56, 1.12, 1.2); suena("typing", 24.36, .72, 1.2, 1.15); suena("riser", 26.0, .36, 1.9, None, True)
suena("click", 26.0, 1.7); suena("impact-bass-2", 26.04, .42, 1.0, None, True); suena("whoosh-short", 27.66, .42, .85); suena("click", 28.5, 1.75); suena("pop", 28.62, .64)
# 7 · las carpetas
suena("whoosh", 30.2, .44, 1.1); suena("whoosh-short", 30.8, .42); suena("click", 33.0, 1.6)
for i in range(9): suena("key-press", 33.12 + i * .085 + .26, 1.5, .9 + .05 * i)
# 8 · tres golpes
suena("impact-bass-1", 35.0, .4, 1.25, .7); suena("whoosh-short", 36.02, .5, .8); pon(fx, cerrojo(), 37.0, 1.0); suena("whoosh-short", 38.08, .38, 1.2); suena("typing", 38.26, .55, 1.0, .5)
# 9 · la lista
suena("whoosh", 39.5, .48, 1.05)
for i in range(6): suena("pop", 40.0 + i * .5, (.62, .86)[i % 2], .9 + .07 * i)
suena("whoosh", 42.86, .5, .95)
# 10 y 11 · los aparatos y el cierre
suena("whoosh", 43.5, .52, .92); suena("typing", 44.12, .56, 1.05, .8); suena("riser", 46.0, .32, 2.6, None, True)
suena("impact-bass-1", 46.0, .6); suena("pop", 47.04, .56); suena("click", 48.0, 1.25)

fin = np.ones(N); a = int(49.3 * SR); fin[a:] = np.cos(np.linspace(0, np.pi / 2, N - a)) ** 1.5
fx = estante(filtra(fx[:N], "highpass", 45), 110, -3.0, -1)
mezcla = (musica[:N] * .6 + fx * .62) * fin[:, None]
mezcla = np.tanh(mezcla * 1.25) / np.tanh(1.25); mezcla *= .93 / np.abs(mezcla).max()
wavfile.write(sys.argv[2], SR, (mezcla * 32767).astype(np.int16))

# ── Lo que se puede medir sin oírlo ──
mono = mezcla.mean(1); solo = musica[:N].mean(1) * .6
bandas = [filtra(mono, "lowpass", 120, 4), filtra(mono, "bandpass", [120, 400], 4), filtra(mono, "bandpass", [400, 2500], 4), filtra(mono, "highpass", 2500, 4)]
print(f"duración {len(mezcla) / SR:.2f} s  pico {np.abs(mezcla).max():.3f}  media {db(mono):.1f} dB  en un teléfono {db(movil(mono)):.1f} dB  ancho (lados/centro) {db(mezcla[:, 0] - mezcla[:, 1]) - db(mezcla.sum(1)):.1f} dB")
tel, tel_m, tel_f = movil(mono), movil(solo), movil(fx.mean(1) * .62)
print("seg   total  música  <120  120-400  400-2500  >2500 | teléfono: total  música  efectos")
def compara(t): i = int((t + 1 / 30) * SR); j = i + int(.045 * SR); return db(tel_f[i:j]) - db(tel_m[i:j])
print("efectos sobre la música, en un teléfono (dB): " + "  ".join(f"{n}@{t:g} {compara(t):+.0f}" for n, t in lista))
for s in range(int(DUR)): i, j = s * SR, (s + 1) * SR; print(f"{s:2d}  {db(mono[i:j]):6.1f} {db(solo[i:j]):6.1f} " + " ".join(f"{db(b[i:j]):7.1f}" for b in bandas) + f" | {db(tel[i:j]):7.1f} {db(tel_m[i:j]):7.1f} {db(tel_f[i:j]):7.1f}")
