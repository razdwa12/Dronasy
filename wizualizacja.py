import time
import pybullet as p


class Wizualizacja:

    def __init__(self, env, ref, predkosc=1.0, kamera=True, odleglosc=1.5):
        self.env = env
        self.klient = env.CLIENT
        self.ref = ref
        self.predkosc = predkosc
        self.kamera = kamera
        self.odleglosc = odleglosc
        self.dt = 1.0 / env.CTRL_FREQ
        self.ostatni_czas = time.time()
        self.poprzedni = None
        self.napis = -1

        # Zadanie W.1
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.klient)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0, physicsClientId=self.klient)

        # Zadanie W.2
        krok = max(1, len(ref) // 400)
        for i in range(0, len(ref) - krok, krok):
            p.addUserDebugLine(ref[i], ref[i + krok], [0, 0.8, 0], lineWidth=3,
                               physicsClientId=self.klient)
        for punkt, kolor, tekst in [(ref[0], [0, 0, 1], "START"), (ref[-1], [1, 0, 1], "CEL")]:
            p.addUserDebugLine(punkt, [punkt[0], punkt[1], 0], kolor, lineWidth=2,
                               physicsClientId=self.klient)
            p.addUserDebugText(tekst, [punkt[0], punkt[1], punkt[2] + 0.15], kolor,
                               textSize=1.5, physicsClientId=self.klient)
        self.ustaw_kamere(ref[0])

    def ustaw_kamere(self, cel, yaw=-30, pitch=-35):
        p.resetDebugVisualizerCamera(cameraDistance=self.odleglosc, cameraYaw=yaw,
                                     cameraPitch=pitch, cameraTargetPosition=cel,
                                     physicsClientId=self.klient)

    def krok(self, pozycja, nr_kroku, blad_m=None):
        # Zadanie W.3
        if self.poprzedni is not None and nr_kroku % 2 == 0:
            p.addUserDebugLine(self.poprzedni, pozycja, [1, 0, 0], lineWidth=3,
                               physicsClientId=self.klient)
            self.poprzedni = list(pozycja)
        if self.poprzedni is None:
            self.poprzedni = list(pozycja)

        # Zadanie W.4
        if self.kamera:
            kam = p.getDebugVisualizerCamera(physicsClientId=self.klient)
            self.ustaw_kamere(pozycja, yaw=kam[8], pitch=kam[9])

        # Zadanie W.5
        if nr_kroku % 10 == 0:
            tekst = "t = %.1f s" % (nr_kroku * self.dt)
            if blad_m is not None:
                tekst += "   blad = %.1f m" % blad_m
            self.napis = p.addUserDebugText(tekst, [pozycja[0], pozycja[1], pozycja[2] + 0.25],
                                            [0, 0, 0], textSize=1.2,
                                            replaceItemUniqueId=self.napis,
                                            physicsClientId=self.klient)

        # Zadanie W.6
        czekaj = self.dt / self.predkosc - (time.time() - self.ostatni_czas)
        if czekaj > 0:
            time.sleep(czekaj)
        self.ostatni_czas = time.time()
