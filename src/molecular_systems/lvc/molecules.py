from chain_mapping.shared.constants import HARTREE_TO_EV

from .layout import RouterLayout
from .system import ElectronicSystem

__all__ = [
    "METHYLENE_BLUE", "METHYLENE_BLUE_BLOCKS", "METHYLENE_BLUE_LAYOUTS",
    "TOY_MODEL", "TOY_MODEL_BLOCKS", "TOY_MODEL_LAYOUTS",
    "PORPHIN", "PORPHIN_BLOCKS", "PORPHIN_LAYOUTS",
]


METHYLENE_BLUE = ElectronicSystem(
    name="methylene_blue",
    states=("D1", "D2"),
    energies=(0.14837152039509222, 0.15712783413086184),
    couplings=(0.00019190622820434788,),
    dipoles=(0.49521456073613873, 2.1986185563837273),
)

# Interstate coupling bath uncorrelated with tuning baths
METHYLENE_BLUE_BLOCKS = (("D1", "D2"), ("D1_D2",))

METHYLENE_BLUE_LAYOUTS = {
    "flat": RouterLayout(),
    "tuning": RouterLayout({"tuning": ("D1", "D2")}),
}


TOY_MODEL = ElectronicSystem(
    name="toy_model",
    states=("S1", "S2", "S3"),
    energies=tuple(value / HARTREE_TO_EV for value in (2.0, 2.2, 2.4)),
    couplings=(0.0, 0.0, 0.0),
    dipoles=(1.0, 0.7, 0.3),
)

TOY_MODEL_BLOCKS = (("S1", "S2", "S3"), ("S1_S2", "S1_S3", "S2_S3"))

TOY_MODEL_LAYOUTS = {
    "s1s2_renormalized": RouterLayout({
        "tuning": ({"s1_s2": ("S1", "S2")}, "S3"),
        "coupling": ({"s3": ("S1_S3", "S2_S3")}, "S1_S2"),
    }),
    "nested_s1s2_router": RouterLayout({
        "tuning": ({"s1_s2": ({"router2": ("S1", "S2")},)}, "S3"),
        "coupling": ("S1_S2", "S1_S3", "S2_S3"),
    }),
    "flat": RouterLayout(),
}


_AG = ("Qx", "Qy", "Bx", "By", "Qx_Bx", "Qy_By")
_B1G = ("Qx_Qy", "Bx_By", "Qx_By", "Qy_Bx")

PORPHIN = ElectronicSystem(
    name="porphin_D2h",
    states=("Qx", "Qy", "Bx", "By"),
    energies=(0.08816154082945304, 0.08116255702769205, 0.1318684939867692, 0.12824307200213594),
    couplings=(1.1070886504439206e-05, -0.0002694223784822791, -5.273439980714798e-05, 1.7846516413528678e-05, -7.284582557052539e-05, -2.613836433350542e-05),
    dipoles=(0.1989664014787581, 0.18415585775157872, 3.5156335675734494, 3.0949354810195575),
)

# D2h: only same irrep (Ag or B1g) coordinates correlate
PORPHIN_BLOCKS = (_AG, _B1G)

PORPHIN_LAYOUTS = {
    "binary": RouterLayout(
        {
            "q": ({"q_tuning": ("Qx", "Qy")}, "Qx_Qy"),
            "qb": ({"qb_ag": ("Qx_Bx", "Qy_By")}, {"qb_b1g": ("Qx_By", "Qy_Bx")}),
            "b": ({"b_tuning": ("Bx", "By")}, "Bx_By"),
        },
    ),
    "grouped": RouterLayout(
        {
            "q": ("Qx", "Qy", "Qx_Qy"),
            "qb": ("Qx_Bx", "Qx_By", "Qy_Bx", "Qy_By"),
            "b": ("Bx", "By", "Bx_By"),
        }
    ),
    "flat": RouterLayout(),
}
