__all__ = [
    "Intention",
    "dfdelegate",
    "make_symbolic",
    "symbolic_evaluation",
    "group_delegation",
    "flatten"
]

import warnings
from .. import pipe, add_pipe  # Use grama pipe to preserve metadata
from functools import partial, wraps
from numpy import zeros, array
from pandas import Series, Index, DataFrame, concat


def _recursive_apply(f, l):
    if isinstance(l, (list, tuple)):
        out = [_recursive_apply(f, l_) for l_ in l]
        if isinstance(l, tuple):
            out = tuple(out)
        return out
    return f(l)


def contextualize(arg, context):
    if isinstance(arg, Intention):
        arg = arg.evaluate(context)
    return arg


def flatten(l):
    for el in l:
        if isinstance(el, (tuple, list)):
            yield from flatten(el)
        else:
            yield el


def _check_delayed_eval(args, kwargs):
    check = lambda x: isinstance(x, Intention)
    delay = any([a for a in flatten(_recursive_apply(check, args))])
    delay = delay or any(
        [v for v in flatten(_recursive_apply(check, list(kwargs.values())))]
    )
    return delay


def _context_args(args):
    return lambda x: _recursive_apply(partial(contextualize, context=x), args)


def _context_kwargs(kwargs):
    values_ = lambda x: _recursive_apply(
        partial(contextualize, context=x), list(kwargs.values())
    )
    return lambda x: {k: v for k, v in zip(kwargs.keys(), values_(x))}


def _delayed_function(function, args, kwargs):
    return lambda x: function(*_context_args(args)(x), **_context_kwargs(kwargs)(x))


def make_symbolic(f):
    def wrapper(*args, **kwargs):
        delay = _check_delayed_eval(args, kwargs)
        if delay:
            delayed = _delayed_function(f, args, kwargs)
            return Intention(delayed)
        return f(*args, **kwargs)

    ## Preserve documentation
    wrapper.__doc__ = f.__doc__
    wrapper.__name__ = f.__name__

    return wrapper


class Intention(object):
    def __init__(self, function=lambda x: x, invert=False):
        self.function = function
        self.inverted = invert

    def evaluate(self, context):
        return self.function(context)

    def __getattr__(self, attribute):
        return Intention(
            lambda x: getattr(self.function(x), attribute), invert=self.inverted
        )

    def __invert__(self):
        return Intention(self.function, invert=not self.inverted)

    def __call__(self, *args, **kwargs):
        return Intention(
            lambda x: self.function(x)(
                *_context_args(args)(x), **_context_kwargs(kwargs)(x)
            ),
            invert=self.inverted,
        )


_magic_method_names = [
    "__abs__",
    "__add__",
    "__and__",
    "__cmp__",
    "__complex__",
    "__contains__",
    "__delattr__",
    "__delete__",
    "__delitem__",
    "__delslice__",
    "__div__",
    "__divmod__",
    "__enter__",
    "__eq__",
    "__exit__",
    "__float__",
    "__floordiv__",
    "__ge__",
    "__get__",
    "__getitem__",
    "__getslice__",
    "__gt__",
    "__hash__",
    "__hex__",
    "__iadd__",
    "__iand__",
    "__idiv__",
    "__ifloordiv__",
    "__ilshift__",
    "__imod__",
    "__imul__",
    "__index__",
    "__int__",
    "__ior__",
    "__ipow__",
    "__irshift__",
    "__isub__",
    "__iter__",
    "__itruediv__",
    "__ixor__",
    "__le__",
    "__len__",
    "__long__",
    "__lshift__",
    "__lt__",
    "__mod__",
    "__mul__",
    "__ne__",
    "__neg__",
    "__nonzero__",
    "__oct__",
    "__or__",
    "__pos__",
    "__pow__",
    "__radd__",
    "__rand__",
    "__rcmp__",
    "__rdiv__",
    "__rdivmod__",  # '__repr__',
    "__reversed__",
    "__rfloordiv__",
    "__rlshift__",
    "__rmod__",
    "__rmul__",
    "__ror__",
    "__rpow__",
    "__rrshift__",
    "__rshift__",
    "__rsub__",
    "__rtruediv__",
    "__rxor__",
    "__set__",
    "__setitem__",
    "__setslice__",
    "__sub__",
    "__truediv__",
    "__unicode__",
    "__xor__",
    "__str__",
]


def _set_magic_method(name):
    def magic_method(self, *args, **kwargs):
        return Intention(
            lambda x: getattr(self.function(x), name)(
                *_context_args(args)(x), **_context_kwargs(kwargs)(x)
            ),
            invert=self.inverted,
        )

    return magic_method


for name in _magic_method_names:
    setattr(Intention, name, _set_magic_method(name))


class IntentionEvaluator(object):
    """
    Parent class for symbolic argument decorators.
    Default behavior is to recursively turn the arguments and keyword
    arguments of a decorated function into `symbolic.Call` objects that
    can be evaluated against a pandas DataFrame as it comes down a pipe.
    """

    __name__ = "IntentionEvaluator"

    def __init__(
        self, function, eval_symbols=True, eval_as_label=[], eval_as_selector=[]
    ):
        super(IntentionEvaluator, self).__init__()
        self.function = function
        self.__doc__ = function.__doc__

        self.eval_symbols = eval_symbols
        self.eval_as_label = eval_as_label
        self.eval_as_selector = eval_as_selector

    def _evaluate(self, df, arg):
        if isinstance(arg, Intention):
            negate = arg.inverted
            arg = arg.evaluate(df)
            if negate:
                arg = ~arg
        return arg

    def _evaluate_label(self, df, arg):
        arg = self._evaluate(df, arg)

        cols = list(df.columns)
        if isinstance(arg, Series):
            arg = arg.name
        if isinstance(arg, Index):
            arg = list(arg)
        if isinstance(arg, int):
            arg = cols[arg]
        return arg

    def _evaluate_selector(self, df, arg):
        negate = False
        if isinstance(arg, Intention):
            negate = arg.inverted
            arg = arg.evaluate(df)

        cols = list(df.columns)
        if isinstance(arg, Series):
            arg = [cols.index(arg.name)]
        if isinstance(arg, Index):
            arg = [cols.index(i) for i in list(arg)]
        if isinstance(arg, DataFrame):
            arg = [cols.index(i) for i in arg.columns]
        if isinstance(arg, int):
            arg = [arg]
        if isinstance(arg, str):
            arg = [cols.index(arg)]
        if isinstance(arg, (list, tuple)):
            arg = [cols.index(i) if isinstance(i, str) else i for i in arg]

        selection_vector = zeros(df.shape[1])
        col_idx = array(arg)

        if negate and len(col_idx) > 0:
            selection_vector[col_idx] = -1
        elif len(col_idx) > 0:
            selection_vector[col_idx] = 1
        return selection_vector

    def _evaluator_loop(self, df, arg, eval_func):
        if isinstance(arg, (list, tuple)):
            return [self._evaluator_loop(df, a_, eval_func) for a_ in arg]
        return eval_func(df, arg)

    def _symbolic_eval(self, df, arg):
        return self._evaluator_loop(df, arg, self._evaluate)

    def _symbolic_to_label(self, df, arg):
        return self._evaluator_loop(df, arg, self._evaluate_label)

    def _symbolic_to_selector(self, df, arg):
        return self._evaluator_loop(df, arg, self._evaluate_selector)

    def _recursive_arg_eval(self, df, args):
        eval_symbols = self._find_eval_args(self.eval_symbols, args)
        eval_as_label = self._find_eval_args(self.eval_as_label, args)
        eval_as_selector = self._find_eval_args(self.eval_as_selector, args)

        return [
            self._symbolic_to_label(df, a)
            if i in eval_as_label
            else self._symbolic_to_selector(df, a)
            if i in eval_as_selector
            else self._symbolic_eval(df, a)
            if i in eval_symbols
            else a
            for i, a in enumerate(args)
        ]

    def _recursive_kwarg_eval(self, df, kwargs):
        eval_symbols = self._find_eval_kwargs(self.eval_symbols, kwargs)
        eval_as_label = self._find_eval_kwargs(self.eval_as_label, kwargs)
        eval_as_selector = self._find_eval_kwargs(self.eval_as_selector, kwargs)

        return {
            k: (
                self._symbolic_to_label(df, v)
                if k in eval_as_label
                else self._symbolic_to_selector(df, v)
                if k in eval_as_selector
                else self._symbolic_eval(df, v)
                if k in eval_symbols
                else v
            )
            for k, v in kwargs.items()
        }

    def _find_eval_args(self, request, args):
        if (request is True) or ("*" in request):
            return [i for i in range(len(args))]
        if request in [None, False]:
            return []
        return request

    def _find_eval_kwargs(self, request, kwargs):
        if (request is True) or ("**" in request):
            return [k for k in kwargs.keys()]
        if request in [None, False]:
            return []
        return request

    def __call__(self, *args, **kwargs):
        df = args[0]

        args = self._recursive_arg_eval(df, args[1:])
        kwargs = self._recursive_kwarg_eval(df, kwargs)

        return self.function(df, *args, **kwargs)


def symbolic_evaluation(
    function=None, eval_symbols=True, eval_as_label=[], eval_as_selector=[]
):
    if function:
        return IntentionEvaluator(function)

    @wraps(function)
    def wrapper(function):
        return IntentionEvaluator(
            function,
            eval_symbols=eval_symbols,
            eval_as_label=eval_as_label,
            eval_as_selector=eval_as_selector,
        )

    return wrapper


class group_delegation(object):

    __name__ = "group_delegation"

    def __init__(self, function):
        self.function = function
        self.__doc__ = function.__doc__

    def _apply(self, df, *args, **kwargs):
        grouped_by = list(df._grouped_by)
        grouped = df.groupby(grouped_by)

        # NOTE: pandas>=3 drops the grouping columns from each group passed
        # to `groupby.apply()`; iterate over groups manually to keep them,
        # and stack results with the group keys (matching group_keys=True)
        keys, results = [], []
        for key, group in grouped:
            keys.append(key)
            results.append(self.function(group, *args, **kwargs))
        if len(results) == 0:
            dff = df.iloc[0:0]
        else:
            dff = concat(results, keys=keys, names=grouped_by)
        # Save all the metadata attributes back into the new data frame
        for field in df._metadata:
            setattr(dff, field, getattr(df, field))
        df = dff

        for name in df.index.names[:-1]:
            if name in df:
                df.reset_index(level=0, drop=True, inplace=True)
            else:
                df.reset_index(level=0, inplace=True)

        if (df.index == 0).all():
            df.reset_index(drop=True, inplace=True)

        return df

    def __call__(self, *args, **kwargs):
        grouped_by = getattr(args[0], "_grouped_by", None)
        if (grouped_by is None) or not all([g in args[0].columns for g in grouped_by]):
            return self.function(*args, **kwargs)

        applied = self._apply(args[0], *args[1:], **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            applied._grouped_by = grouped_by

        return applied


def dfpipe(f):
    return add_pipe(group_delegation(symbolic_evaluation(f)))


def dfdelegate(f):
    class addName(group_delegation):
        __name__ = f.__name__
    return addName(group_delegation(symbolic_evaluation(f)))
