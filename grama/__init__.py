# Import core
# --------------------------------------------------
from .tools import *
from .core import *

# Import dfply
# --------------------------------------------------
from .dfply import *
from .dataframe import *

# Marginals uses make_symbolic decorator
from .marginals import *

# Add functionality to dfply
from .string_helpers import *
from .mutate_helpers import *

## Load plotnine lazily
# --------------------------------------------------
# plotnine (and matplotlib) are slow to import, so grama re-exports
# plotnine's names on first access (e.g. `gr.ggplot`) via PEP 562 rather
# than with `from plotnine import *`
def _plotnine_names():
    import plotnine
    return plotnine.__all__


def __getattr__(name):
    if name == "__all__":
        # Support `from grama import *`, including plotnine's names
        public = [n for n in globals() if not n.startswith("_")]
        return sorted(set(public).union(_plotnine_names()))
    if not name.startswith("_") and name in _plotnine_names():
        import plotnine
        value = getattr(plotnine, name)
        globals()[name] = value  # Cache so later lookups skip __getattr__
        return value
    raise AttributeError("module 'grama' has no attribute {!r}".format(name))


def __dir__():
    return sorted(set(globals()).union(_plotnine_names()))

## Load grama tools
# --------------------------------------------------
from .eval_defaults import *
from .tran_tools import *

from .comp_building import *
from .comp_metamodels import *
from .eval_random import *
from .eval_tail import *
from .eval_opt import *
from .eval_pnd import *
from .eval_contour import *
from .tran_pivot import *
from .tran_shapley import *
from .tran_summaries import *
from .support import *
from .tran_is import *

from .fit_synonyms import *
from .plot_auto import *

## Load extras
# --------------------------------------------------
from .eval import *
from .fit import *
from .psdr import *
from .tran import *
from .spc import *
