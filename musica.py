# Música y efectos del tráiler, hechos por programa: nadie puede reclamar los derechos de la música.
#   python3 musica.py <carpeta con los efectos en .wav a 48 kHz> <salida.wav>
# 120 golpes por minuto (medio segundo cada uno). Los cambios caen donde cambia la imagen: 8 el nombre, 15 la foto, 24 la página, 33 los golpes, 40 el cierre.
import os, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR, DUR = 48000, 45.0
N, COLA = int(SR * DUR), SR * 4
azar = np.random.default_rng(20261229)
t_ = lambda d: np.arange(int(d * SR)) / SR
hz = lambda n: 440.0 * 2 ** ((n - 69) / 12)
ruido = lambda d: azar.standard_normal(int(d * SR))
def filtra(x, tipo, f, orden=2): return sosfilt(butter(orden, f, btype=tipo, fs=SR, output="sos"), x, axis=0)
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
    t = t_(.36); f = 47 + 105 * np.exp(-t / .03) + 190 * np.exp(-t / .006)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / .12) + filtra(ruido(.36), "highpass", 2600) * np.exp(-t / .0035) * .22
    return np.tanh(2.1 * fuerte * x) * .9
def palma():
    t = t_(.34); e = sum((t >= d) * np.exp(-np.maximum(t - d, 0) / .006) for d in (0, .011, .022)) + (t >= .03) * np.exp(-np.maximum(t - .03, 0) / .085) * .75
    return filtra(ruido(.34), "bandpass", [900, 5600]) * e * .62
def plato(largo=.024): t = t_(largo * 7); return filtra(ruido(largo * 7), "highpass", 7600, 4) * np.exp(-t / largo) * .8
def sierra(f, d, desafina=0.0, tope=6000, armonicos=16, fija=False):
    t, f = t_(d), f * 2 ** (desafina / 1200); x = np.zeros(len(t))
    for k in range(1, max(1, min(armonicos, int(tope / f))) + 1): x += np.sin(2 * np.pi * f * k * t + (0 if fija else azar.uniform(0, 6.283))) / k
    return x * .55
def bajo(n, d, g=1.0):
    t = t_(d); x = np.sin(2 * np.pi * hz(n) * t) + .55 * filtra(sierra(hz(n), d, 0, 1500, 14, True), "lowpass", 620)
    return np.tanh(2.0 * x) * forma(len(t), .004, min(.05, d / 2)) * np.exp(-t / .55) * g
def gota(n, d=.9, brillo=1.0):
    # Una cuerda de cristal: arranca brillante y se apaga redonda
    t = t_(d); f = hz(n); x = np.zeros(len(t))
    for k in range(1, 9):
        if f * k < 9000: x += np.sin(2 * np.pi * f * k * (1 + .00035 * k * k) * t) * np.exp(-t * (3.0 + 2.5 * k / brillo)) / k ** 1.15
    return x * forma(len(t), .0025, .06) * .62
def colchon(notas, d, corte, sube=.16, baja=.3):
    izq, der = np.zeros(int(d * SR)), np.zeros(int(d * SR))
    for n in notas:
        for c in (-13, -3, 6): izq += sierra(hz(n), d, c, min(6000, corte * 2.6), 14)
        for c in (12, 4, -7): der += sierra(hz(n), d, c, min(6000, corte * 2.6), 14)
    x = np.stack([izq, der], 1) / len(notas)
    return filtra(x, "lowpass", corte) * forma(len(x), sube, baja)[:, None] * .5
def acorde_corto(notas, d=.24, corte=3400):
    x = colchon(notas, d, corte, .004, .09); return x * np.exp(-t_(d) / .13)[:, None] * 1.6

# ── Acordes, uno por compás de dos segundos ──
A = {"Am": ([57, 60, 64, 67, 71], 33), "F": ([53, 57, 60, 64, 67], 29), "G": ([55, 59, 62, 64, 67], 31), "C": ([55, 60, 64, 67, 74], 36)}
CANCION = "Am Am F G C Am F C G Am F G C G Am F C G Am F C C C".split()
en = lambda t: A[CANCION[min(len(CANCION) - 1, int(t / 2 + 1e-6))]]
golpes = lambda a, b, paso: np.arange(int(round(a / paso)), int(round(b / paso))) * paso
dentro = lambda t, *tramos: any(a - 1e-6 <= t < b - 1e-6 for a, b in tramos)

tambor, brillos, graves, gotas, colch, cortos = (pista() for _ in range(6))
BOMBOS = [t for t in golpes(0, 6, .5)] + [6.5, 7.0, 8.0, 9.5, 9.75] + [t for t in golpes(10, 20, .5) if t != 14.5] + [t for t in golpes(20, 22, .5)] + [t for t in golpes(22, 23.5, .25)] + [t for t in golpes(24, 33, .5)] + [25.75, 27.75, 29.75, 31.75] + [33, 33.75, 34.5, 35.25, 36, 36.75] + [t for t in golpes(37.5, 39.5, .5)] + [40.0]
for t in BOMBOS: pon(tambor, bombo(1.15 if dentro(t, (24, 33)) or t in (8.0, 40.0) else 1.0), t, .92 if t % .5 < 1e-6 else .6)
for t in golpes(0, 45, .5):
    if round(t * 2) % 2 == 1 and dentro(t, (4, 6), (10, 14.5), (15, 23), (24, 33), (37.5, 39)): pon(tambor, palma(), t, .34 if t < 6 else .62 if t < 24 else .74)
for i, t in enumerate(golpes(22.75, 23.75, .125)): pon(tambor, palma(), t, .2 + .055 * i)            # redoble antes de la página
for i, t in enumerate(golpes(39.0, 39.75, .125)): pon(tambor, palma(), t, .2 + .07 * i)              # y antes del cierre
for t in golpes(0, 45, .25):
    if round(t * 4) % 2 == 1 and dentro(t, (0, 6), (10, 14.5), (15, 23.5), (24, 33), (37.5, 39.5)): pon(brillos, plato(.05 if t >= 24 else .026), t, .3 if t < 6 else .42 if t < 24 else .5, .12)
for i, t in enumerate(golpes(0, 45, .125)):
    if dentro(t, (10, 14.5), (15, 20), (24, 33), (33, 37.5)): pon(brillos, plato(.012), t, (.1, .2, .13, .24)[i % 4], (-.35, .35)[i % 2])

COMPAS = (0, 3, 6, 8, 11, 14)
for c in range(23):
    notas, raiz = A[CANCION[c]]; t0 = 2.0 * c
    for paso in range(16):
        t = t0 + paso * .125
        # Bajo
        if dentro(t, (0, 6), (10, 14.4), (15, 20)) and paso in COMPAS: pon(graves, bajo(raiz + (12 if paso in (3, 11) else 0), .27), t, .5 if t < 8 else .68)
        if dentro(t, (20, 23.75), (24, 33), (37.5, 39.5)) and paso % 2 == 0: pon(graves, bajo(raiz + (12 if paso % 4 == 2 else 0), .22), t, .64 if t < 24 else .78)
        # Cuerdas de cristal
        orden = [notas[(j * 2 + j // 3) % 5] for j in range(16)]
        if dentro(t, (0, 5.9)) and paso in COMPAS + (13,): pon(gotas, gota(orden[paso] + 12, .7, .8), t, .5, (-.3, .3)[paso % 2])
        if dentro(t, (8.25, 10)) and paso % 4 == 2: pon(gotas, gota(orden[paso] + 24, 1.2, 1.2), t, .34, (-.5, .5)[paso // 4 % 2])
        if dentro(t, (10, 14.4), (15, 20)) and paso in COMPAS + (1, 13): pon(gotas, gota(orden[paso] + 12, .8, 1.0), t, .56, (-.35, .35)[paso % 2])
        if dentro(t, (20, 23.75)): pon(gotas, gota(orden[paso] + (12 if t < 22 else 24), .5, 1.1), t, .3 + .3 * (t - 20) / 4, (-.4, .4)[paso % 2])
        if dentro(t, (37.5, 39.75)): pon(gotas, gota(orden[paso] + (12 if t < 38.75 else 24), .5, 1.1), t, .34 + .1 * (t - 37.5), (-.4, .4)[paso % 2])
    # Colchón
    if t0 < 6: pon(colch, colchon(notas, 2.1, 620), t0, .5)
    elif c == 4: pon(colch, colchon(notas + [79], 2.1, 2600, .02, .4), t0, 1.0)
    elif c in (5, 6, 7, 8, 9): pon(colch, colchon(notas, 2.1, 1250), t0, .72)
    elif c == 10: pon(colch, colchon(notas, 2.1, 1500), t0, .74)
    elif c == 11: pon(colch, colchon(notas, 1.75, 2300, .1, .05), t0, .86)
    elif c in (12, 13, 14, 15): pon(colch, colchon(notas + [notas[0] + 24], 2.1, 2900, .01), t0, .92)
    elif c == 16: pon(colch, colchon(notas, 1.0, 2900, .01, .08), t0, .92)
# Acordes cortos: a contratiempo cuando sale la página, y en cada uno de los tres golpes
for t in golpes(24, 33, .5): pon(cortos, acorde_corto([n + 12 for n in en(t)[0][1:]]), t + .25, .5)
for t in (33.0, 34.5, 36.0): pon(cortos, acorde_corto([n + 12 for n in en(t)[0]], .5, 4200), t, 1.25); pon(graves, bajo(en(t)[1] + 12, .6), t, .9)
for t in (33.75, 35.25, 36.75): pon(cortos, acorde_corto([n + 12 for n in en(t)[0]], .3, 2600), t, .7); pon(graves, bajo(en(t)[1] + 12, .4), t, .6)
pon(cortos, acorde_corto([n + 12 for n in A["G"][0]], .5, 3600), 6.5, .9)
pon(colch, colchon(A["F"][0], 1.1, 1500, .2, .1), 37.5, .8); pon(colch, colchon(A["G"][0], 1.2, 2600, .1, .05), 38.6, .95)
# La melodía, solo en el momento grande
for c, m in {12: ((0, 76), (3, 79), (6, 81), (8, 79), (11, 76), (14, 74)), 13: ((0, 74), (3, 79), (6, 83), (8, 81), (11, 79), (14, 74)), 14: ((0, 72), (3, 76), (6, 81), (8, 79), (11, 76), (14, 72)), 15: ((0, 72), (3, 77), (6, 81), (8, 84), (11, 81), (14, 79)), 16: ((0, 76), (3, 79), (6, 84))}.items():
    for paso, n in m: pon(gotas, gota(n, 1.0, 1.5), 2.0 * c + paso * .125, .8); pon(gotas, gota(n + 12, .7, 1.2), 2.0 * c + paso * .125, .26, .3)
# El cierre: un acorde largo y unas gotas que se apagan
pon(colch, colchon([48] + A["C"][0] + [79], 5.4, 2400, .012, 2.6), 40.0, 1.15); pon(graves, bajo(36, 2.4), 40.0, .95)
for j, n in enumerate((84, 79, 76, 74, 72, 79, 76, 72, 67)): pon(gotas, gota(n, 1.8, 1.1), 40.5 + j * .375, .5 * .86 ** j, (-.35, .35)[j % 2])

# ── Espacio: eco y sala ──
eco = np.zeros_like(gotas)
for k in range(1, 5): d = int(.375 * k * SR); eco[d:] += gotas[:-d][:, ::(-1 if k % 2 else 1)] * .36 ** k
gotas = gotas + eco
tt = t_(1.9); sala = filtra(filtra(azar.standard_normal((len(tt), 2)) * np.exp(-tt / .42)[:, None], "highpass", 320), "lowpass", 6200); sala /= np.sqrt((sala ** 2).sum(0))
manda = gotas * .5 + colch * .28 + cortos * .55 + filtra(tambor, "highpass", 700) * .22
lejos = np.stack([fftconvolve(manda[:, i], sala[:, i])[:len(manda)] for i in (0, 1)], 1)
# El bombo aparta un poco lo demás, como respira la música de baile
aire = np.ones(N + COLA); reloj = np.arange(N + COLA) / SR
for b in BOMBOS: i = int(b * SR); d = reloj[i:i + SR // 2] - b; aire[i:i + SR // 2] = np.minimum(aire[i:i + SR // 2], 1 - .62 * np.exp(-d / .1))
aire = aire[:, None]
musica = tambor * .95 + brillos * .5 + graves * .62 * aire + gotas * .62 * (.45 + .55 * aire) + colch * .52 * aire + cortos * .5 * (.5 + .5 * aire) + lejos * .42 * (.4 + .6 * aire)
musica = filtra(musica, "highpass", 32)
# Un hueco de silencio antes de los tres momentos grandes: lo que viene después pesa el doble
for a, b in ((7.62, 7.99), (23.78, 23.99), (39.8, 39.99)): i, j = int(a * SR), int(b * SR); musica[i:j] *= np.linspace(1, .12, j - i)[:, None]
musica = np.tanh(musica / np.abs(musica[:N]).max() * 2.1) / np.tanh(2.1)

# ── Efectos: cada uno con su causa en la pantalla ──
def lee(nombre):
    _, x = wavfile.read(os.path.join(sys.argv[1], nombre + ".wav")); x = x.astype(float) / 32768
    x = np.stack([x, x], 1) if x.ndim == 1 else x; m = np.abs(x).max() or 1; i = int(np.argmax(np.abs(x).max(1) > .32 * m))
    return x / m, i
HAY = {n: lee(n) for n in ("click", "click-soft", "key-press", "typing", "pop", "riser", "impact-bass-1", "impact-bass-2", "whoosh", "whoosh-short", "whoosh-cinematic")}
def tono(x, r): i = np.arange(0, len(x) - 1, r); b = i.astype(int); f = (i - b)[:, None]; return x[b] * (1 - f) + x[b + 1] * f
fx = pista()
def suena(nombre, t, g=.5, r=1.0, corta=None, al_pico=False):
    x, i = HAY[nombre]; i = int(np.argmax(np.abs(x).max(1))) if al_pico else i; x = tono(x, r) if r != 1 else x; i = int(i / r)
    if corta: x = x[:i + int(corta * SR)] * forma(len(x[:i + int(corta * SR)]), .001, .06)[:, None]
    pon(fx, x, t + 1 / 30 - i / SR, g)
def obturador():
    t = t_(.2); g = lambda d, c: (t >= d) * np.exp(-np.maximum(t - d, 0) / c); n = filtra(ruido(.2), "bandpass", [1300, 8200])
    return n * (g(0, .008) + .8 * g(.062, .012)) + np.sin(2 * np.pi * 170 * t) * g(0, .018) * .8
def cerrojo():
    t = t_(.3); g = lambda d, c: (t >= d) * np.exp(-np.maximum(t - d, 0) / c); n = filtra(ruido(.3), "bandpass", [700, 6500])
    return n * (g(0, .006) + .9 * g(.045, .02)) + np.sin(2 * np.pi * 135 * t) * g(.045, .05) * 1.1 + (np.sin(2 * np.pi * 2130 * t) + .6 * np.sin(2 * np.pi * 3270 * t)) * g(.045, .035) * .12
for i, t in enumerate((.5, 1.0, 1.5, 2.0, 2.5)): suena("key-press", t, .75, (1.0, 1.08, .92, 1.05, .97)[i])
suena("whoosh-short", 3.55, .42); suena("click", 6.0, .85); suena("key-press", 6.5, .95, .82); suena("whoosh", 6.7, .4, .9); suena("whoosh", 7.86, .55, .8)
suena("impact-bass-1", 8.0, .8)
suena("typing", 10.42, .4, 1.0, .95); suena("click", 11.5, .85); suena("whoosh-short", 11.6, .34, 1.1)
pon(fx, obturador(), 15.0 + 1 / 30, .5); pon(fx, obturador(), 16.0 + 1 / 30, .85); suena("whoosh-short", 16.36, .42, .92); suena("pop", 16.76, .5)
suena("click", 18.92, .8); suena("whoosh", 20.45, .5, 1.05)
suena("typing", 21.14, .36, 1.12, 1.2); suena("typing", 22.36, .36, 1.2, 1.15); suena("riser", 24.0, .34, 1.9, None, True)
suena("click", 24.0, .9); suena("impact-bass-2", 24.04, .62, 1.0, None, True); suena("whoosh-short", 25.66, .4, .85); suena("click", 26.5, .85); suena("pop", 26.62, .6)
suena("whoosh", 28.2, .42, 1.1); suena("whoosh-short", 28.8, .4); suena("click", 31.0, .9)
for i in range(9): suena("key-press", 31.12 + i * .085 + .26, .5, .9 + .05 * i)
suena("impact-bass-1", 33.0, .4, 1.25, .7); suena("whoosh-short", 33.76, .5, .8)
pon(fx, cerrojo(), 35.0, .95); suena("whoosh-short", 36.08, .36, 1.2); suena("typing", 36.38, .4, 1.0, .62)
suena("whoosh", 37.5, .5, .92); suena("typing", 38.22, .32, 1.05, .8); suena("riser", 40.0, .3, 2.6, None, True)
suena("impact-bass-1", 40.0, .85); suena("pop", 41.04, .42); suena("click", 42.0, .85)

fin = np.ones(N); a = int(43.3 * SR); fin[a:] = np.cos(np.linspace(0, np.pi / 2, N - a)) ** 1.5
mezcla = (musica[:N] * .6 + filtra(fx[:N], "highpass", 40) * .62) * fin[:, None]
mezcla = np.tanh(mezcla * 1.25) / np.tanh(1.25); mezcla *= .93 / np.abs(mezcla).max()
wavfile.write(sys.argv[2], SR, (mezcla * 32767).astype(np.int16))

# ── Lo que se puede medir sin oírlo ──
db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9); mono = mezcla.mean(1); solo = musica[:N].mean(1) * .6
bandas = [filtra(mono, "lowpass", 120, 4), filtra(mono, "bandpass", [120, 400], 4), filtra(mono, "bandpass", [400, 2500], 4), filtra(mono, "highpass", 2500, 4)]
print(f"duración {len(mezcla) / SR:.2f} s  pico {np.abs(mezcla).max():.3f}  media {db(mono):.1f} dB  ancho (lados/centro) {db(mezcla[:, 0] - mezcla[:, 1]) - db(mezcla.sum(1)):.1f} dB")
print("seg   total  música  <120  120-400  400-2500  >2500")
for s in range(45): i, j = s * SR, (s + 1) * SR; print(f"{s:2d}  {db(mono[i:j]):6.1f} {db(solo[i:j]):6.1f} " + " ".join(f"{db(b[i:j]):7.1f}" for b in bandas))
