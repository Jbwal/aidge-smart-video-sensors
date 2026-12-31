"""
Affiche en direct l'image de la caméra ColibryNPU, les personnes suivies (rouge, avec leur
numéro), les détections brutes du modèle (gris), la ligne de comptage, et un bandeau : cadence et
performance mesurées par la puce, consommation estimée (ou mesurée avec --courant), pour le
firmware person_cam (STREAMING=1 dans main.cpp). Lecture par l'interface SPIS de la ColibryProbe,
même protocole que examples/41_bike_counter_light/stream_and_track.py.

    python3 stream_persons.py                       # SDK dans ~/colibryNPU_SDK
    python3 stream_persons.py --sdk ~/sdk_ref       # autre SDK
    python3 stream_persons.py --courant 42          # consommation réelle, ampèremètre sur J1 (mA)
    python3 stream_persons.py --save images_cam     # enregistre aussi chaque image 160x120 en PNG

Fermer la fenêtre ou appuyer sur q pour quitter. Dépendances : numpy, pillow, pyftdi, tkinter
(sudo apt install python3-tk si « No module named tkinter »).
"""
import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw, ImageFont, ImageTk

CAMIF_IMG_SIZE_CFG_ADDR = 0x2001E004
SCU_CORE_MSG_1 = 0x20010054           # adresse de stream_frame publiée par le firmware
MSG_NO_STREAMING, MSG_READ_REGISTER, MSG_WAITING_FOR_DL = 0, 3, 5
MSG_READY_FOR_DL, MSG_OUTPUT_FETCHED = 10, 20
STREAM_MAGIC = 0x34524550     # "PER4" : image lue dans la copie SRAM du firmware + mesures
MAX_DET, MAX_TRK = 12, 10


class Box(ctypes.Structure):
    _fields_ = [("x1", ctypes.c_uint16), ("y1", ctypes.c_uint16), ("x2", ctypes.c_uint16),
                ("y2", ctypes.c_uint16), ("score_pct", ctypes.c_uint16), ("id", ctypes.c_uint16)]


class Frame(ctypes.Structure):
    _fields_ = [("magic", ctypes.c_uint32), ("frame", ctypes.c_uint32), ("infer_us", ctypes.c_uint32),
                ("n_det", ctypes.c_uint16), ("n_trk", ctypes.c_uint16),
                ("count_in", ctypes.c_uint32), ("count_out", ctypes.c_uint32),
                ("line", ctypes.c_int16 * 4), ("det", Box * MAX_DET), ("trk", Box * MAX_TRK),
                ("img_addr", ctypes.c_uint32), ("fps_x10", ctypes.c_uint16), ("cam_fps_x10", ctypes.c_uint16),
                ("clk_mhz", ctypes.c_uint16), ("vdd_mv", ctypes.c_uint16), ("flags", ctypes.c_uint32),
                ("wait_us", ctypes.c_uint32), ("infer_avg_us", ctypes.c_uint32), ("fetch_us", ctypes.c_uint32),
                ("post_us", ctypes.c_uint32), ("size_err", ctypes.c_uint32)]


assert ctypes.sizeof(Frame) == 332, "doit correspondre à stream_frame_t (main.cpp)"


MODEL_MMAC = 78.2             # modèle v2, src/arch_specs.py
MAC_PER_CYCLE = 16            # NNPA, spec produit tableau 19
VBAT = 3.3                    # tension au cavalier J1 de la sonde


def power_estimate(fr):
    """
    ESTIMATION (mW) de la puissance du coeur de la puce, pas une mesure : la carte n'a pas de
    capteur de courant. Chiffres de la spec v1.0, mis à l'échelle par fréquence x tension^2 :
      NNPA en inférence : 1,3 mW à 30 MHz / 0,8 V (tableau 19, mesuré sur un autre modèle)
      CPU               : 20 uA/MHz (page 1, supposé donné à 0,8 V), actif en permanence ici
    Exclut caméra, flash, LED, nRF52832, régulateurs, entrées/sorties et courant de fuite.
    Retourne (moyenne totale, NNPA pendant l'inférence, énergie NNPA par inférence en mJ).
    """
    f, v2 = fr.clk_mhz, (fr.vdd_mv / 800.0) ** 2
    nnpa = 1.3 * f / 30.0 * v2
    cpu = 0.020 * f * 0.8 * v2
    duty = fr.infer_avg_us * fr.fps_x10 / 10 / 1e6
    return nnpa * duty + cpu, nnpa, nnpa * fr.infer_avg_us / 1e6


def panel_columns(fr, fps_pc, current_ma):
    """Textes du bandeau : [(titre, [lignes])]. ASCII seulement (police par défaut de Pillow)."""
    det = ("DETECTION", [f"Personnes : {fr.n_trk}", f"Boites brutes : {fr.n_det}",
                         f"Entrees : {fr.count_in}", f"Sorties : {fr.count_out}", f"Image no {fr.frame}"])
    if not fr.fps_x10:
        return [det, ("CADENCE", ["mesure en cours..."]), ("PERFORMANCE", ["mesure en cours..."]),
                ("CONSOMMATION", ["mesure en cours..."])]
    chip = fr.fps_x10 / 10
    cam = f"{fr.cam_fps_x10 / 10:.1f} img/s" if fr.cam_fps_x10 else "inconnue"
    inf = fr.infer_avg_us
    gmacs = MODEL_MMAC / inf * 1000
    cad = ("CADENCE", [f"Puce : {chip:.1f} img/s", f"Camera : {cam}", f"Affichage PC : {fps_pc:.1f} img/s",
                       f"Images invalides : {fr.size_err}"])
    perf = ("PERFORMANCE", [f"Inference : {inf / 1000:.1f} ms", f"Latence : {(inf + fr.fetch_us + fr.post_us) / 1000:.1f} ms",
                            f"Calcul : {gmacs:.2f} GMAC/s", f"Efficacite NNPA : {100 * gmacs * 1000 / (MAC_PER_CYCLE * fr.clk_mhz):.0f} %",
                            f"Occupation NNPA : {inf * chip / 1e4:.0f} %"])
    core = f"{fr.clk_mhz} MHz / {fr.vdd_mv / 1000:.2f} V"
    if current_ma:
        p = current_ma * VBAT
        return [det, cad, perf, ("CONSO MESUREE", [f"Carte : {p:.0f} mW", f"({current_ma:g} mA sous {VBAT} V)",
                                                   f"Par image : {p / chip:.2f} mJ", core])]
    if fr.flags & 1:
        return [det, cad, perf, ("CONSOMMATION", ["non estimable en", "mode LOW_POWER", core])]
    avg, nnpa, mj = power_estimate(fr)
    return [det, cad, perf, ("CONSO ESTIMEE", [f"Coeur puce : ~{avg:.0f} mW", f"NNPA actif : ~{nnpa:.0f} mW",
                                               f"Inference : ~{mj:.2f} mJ", core, "hors camera et carte"])]


def load_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                     # Pillow < 10.1
        return ImageFont.load_default()


PANEL_H = 132


def draw_panel(view, cols, font, bold):
    """Ajoute le bandeau de mesures sous l'image."""
    w = max(view.width, 800)
    out = Image.new("RGB", (w, view.height + PANEL_H), (18, 20, 24))
    out.paste(view, ((w - view.width) // 2, 0))
    d = ImageDraw.Draw(out)
    cw = w // len(cols)
    for i, (title, lines) in enumerate(cols):
        x, y = i * cw + 12, view.height + 9
        d.text((x, y), title, fill=(255, 210, 0), font=bold)
        for k, line in enumerate(lines):
            d.text((x, y + 22 + k * 19), line, fill=(225, 228, 232), font=font)
        if i:
            d.line([i * cw, view.height + 10, i * cw, out.height - 10], fill=(60, 64, 72))
    return out


def descramble_index(height, width):
    """Index de chaque pixel dans la mémoire NNPA (1 canal, packing 3) — même formule que
    colibry_spis_api.descramble_spi_img_nnpa, vectorisée une fois pour toutes."""
    h, w = np.mgrid[0:height, 0:width]
    row = h * ((width + 1) // 2) + w // 2
    col = ((h + w) % 2) * 8 + (row & 7)
    return (row >> 3) * 16 + col


def valid_box(b, width, height):
    """Ignore une boîte aberrante plutôt que de planter l'affichage."""
    return 0 <= b.x1 < b.x2 <= width and 0 <= b.y1 < b.y2 <= height


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sdk", default=os.path.expanduser("~/colibryNPU_SDK"), help="racine du SDK ColibryNPU")
    ap.add_argument("-p", default=None, help="port FTDI (ex. ftdi://ftdi:4232hp:3:6/2)")
    ap.add_argument("--freq", type=float, default=20e6, help="fréquence SPI (Hz)")
    ap.add_argument("--zoom", type=int, default=5, help="agrandissement de l'affichage")
    ap.add_argument("--save", default=None, help="dossier où enregistrer chaque image en PNG")
    ap.add_argument("--no-raw", action="store_true", help="ne pas afficher les détections brutes (gris)")
    ap.add_argument("--courant", type=float, default=None, metavar="MA",
                    help="courant moyen lu sur un ampèremètre à la place du cavalier J1 (mA) : "
                         "affiche la consommation mesurée au lieu de l'estimation")
    args = ap.parse_args()

    sys.path.append(str(Path(args.sdk) / "riscv_runtime" / "tools"))
    from colibry_interfaces.colibry_spis_api import Colibry_spis_api
    ll = Colibry_spis_api(freq=args.freq, channel=2, p=args.p, api_test=False)
    print("Connexion SPIS OK, attente du firmware...")

    while ll.mmap_read(ll.SCU_CORE_MSG0_ADDR) != MSG_READ_REGISTER:
        ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_READ_REGISTER)
    size = ll.mmap_read(CAMIF_IMG_SIZE_CFG_ADDR)
    width, height = size & 0xFFFF, (size >> 16) & 0xFFFF
    frame_addr = ll.mmap_read(SCU_CORE_MSG_1)
    if not 0x10000000 <= frame_addr < 0x10020000:
        ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_NO_STREAMING)
        raise SystemExit("Firmware pas encore prêt : attendre les lignes « img » sur l'UART, puis relancer.")
    n_frame_words = ctypes.sizeof(Frame) // 4
    hdr = Frame.from_buffer_copy(bytes(ll.mmap_readburst(frame_addr, n_frame_words, byte_array=True)))
    if hdr.magic != STREAM_MAGIC:
        ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_NO_STREAMING)
        raise SystemExit(f"Le firmware chargé ne correspond pas à ce script (magic 0x{hdr.magic:08X}) : "
                         "make clean all toflash, puis PWR_OFF.")
    img_addr = hdr.img_addr
    print(f"Image {width}x{height} à 0x{img_addr:X}, résultats à 0x{frame_addr:X}")
    if (width, height) != (160, 120):
        print("ATTENTION : le modèle attend 160x120")
    idx = descramble_index(height, width)
    n_img_words = (idx.max() + 1 + 3) // 4

    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    root.title("ColibryNPU - detection de personnes")
    label = tk.Label(root)
    label.pack()
    font, bold = load_font(14), load_font(15)
    state = {"running": True}
    root.protocol("WM_DELETE_WINDOW", lambda: state.update(running=False))
    root.bind("<Key-q>", lambda e: state.update(running=False))

    ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_WAITING_FOR_DL)
    t_prev, fps, shown = time.time(), 0.0, 0
    try:
        while state["running"]:
            if ll.mmap_read(ll.SCU_CORE_MSG0_ADDR) != MSG_READY_FOR_DL:
                root.update()
                time.sleep(0.001)
                continue
            raw_img = np.frombuffer(bytes(ll.mmap_readburst(img_addr, n_img_words, byte_array=True)), np.uint8)
            fr = Frame.from_buffer_copy(bytes(ll.mmap_readburst(frame_addr, n_frame_words, byte_array=True)))
            ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_OUTPUT_FETCHED)

            img = raw_img[idx]
            if save_dir:
                Image.fromarray(img, "L").save(save_dir / f"img_{fr.frame:06d}.png")

            z = args.zoom
            view = Image.fromarray(img, "L").convert("RGB").resize((width * z, height * z), Image.NEAREST)
            draw = ImageDraw.Draw(view)
            if fr.line[0] >= 0:
                draw.line([fr.line[0] * z, fr.line[1] * z, fr.line[2] * z, fr.line[3] * z],
                          fill=(255, 210, 0), width=2)
            if not args.no_raw:
                for d in fr.det[:min(fr.n_det, MAX_DET)]:
                    if not valid_box(d, width, height):
                        continue
                    draw.rectangle([d.x1 * z, d.y1 * z, d.x2 * z, d.y2 * z], outline=(150, 150, 150), width=1)
            for t in fr.trk[:min(fr.n_trk, MAX_TRK)]:
                if not valid_box(t, width, height):
                    print(f"boîte ignorée #{t.id} [{t.x1},{t.y1},{t.x2},{t.y2}]")
                    continue
                draw.rectangle([t.x1 * z, t.y1 * z, t.x2 * z, t.y2 * z], outline=(255, 40, 40), width=3)
                draw.text((t.x1 * z + 4, max(2, t.y1 * z - 18)), f"#{t.id} {t.score_pct}%", fill=(255, 255, 0), font=font)
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(1e-3, now - t_prev)
            t_prev = now
            view = draw_panel(view, panel_columns(fr, fps, args.courant), font, bold)
            tk_img = ImageTk.PhotoImage(view)
            label.config(image=tk_img)
            label.image = tk_img
            root.update()
            shown += 1
            ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_WAITING_FOR_DL)
    except KeyboardInterrupt:
        pass
    finally:
        ll.mmap_write(ll.SCU_CORE_MSG0_ADDR, MSG_NO_STREAMING)
        root.destroy()
        print(f"{shown} images affichées" + (f", enregistrées dans {save_dir}" if save_dir else ""))


if __name__ == "__main__":
    main()
