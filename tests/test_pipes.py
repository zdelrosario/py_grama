import numpy as np
import pandas as pd
import unittest

from context import grama as gr
from context import models

DF = gr.Intention()


class TestPlumbing(unittest.TestCase):
    """Test implementation of pipe-shortcut functions

    Note that these do not check correctness of the original function,
    just that the piped version matches the non-piped version.
    """

    def setUp(self):
        self.model_default = models.make_test()
        self.df_test = models.df_test_input

    ## Evaluations
    # --------------------------------------------------

    def test_ev_df(self):
        """Check ev_df()
        """
        df_res = gr.eval_df(self.model_default, df=self.df_test)

        self.assertTrue(
            gr.df_equal(df_res, self.model_default >> gr.ev_df(df=self.df_test))
        )

    def test_ev_nominal(self):
        """Check ev_nominal()
        """
        df_res = gr.eval_nominal(self.model_default, df_det="nom")

        self.assertTrue(
            gr.df_equal(df_res, self.model_default >> gr.ev_nominal(df_det="nom"))
        )

    def test_ev_grad_fd(self):
        """Check ev_grad_fd()
        """
        df_res = gr.eval_grad_fd(self.model_default, df_base=self.df_test)

        self.assertTrue(
            gr.df_equal(
                df_res, self.model_default >> gr.ev_grad_fd(df_base=self.df_test)
            )
        )

    def test_ev_conservative(self):
        """Check ev_conservative()
        """
        df_res = gr.eval_conservative(self.model_default, df_det="nom")

        self.assertTrue(
            gr.df_equal(df_res, self.model_default >> gr.ev_conservative(df_det="nom"))
        )

    def test_ev_sample(self):
        """Check ev_sample()
        """
        df_res = gr.eval_sample(self.model_default, n=1, seed=101, df_det="nom")

        self.assertTrue(
            gr.df_equal(
                df_res,
                self.model_default >> gr.ev_sample(seed=101, n=1, df_det="nom")
            )
        )

    def test_ev_sinews(self):
        """Check ev_sinews()
        """
        df_res = gr.eval_sinews(self.model_default, seed=101, df_det="nom")

        self.assertTrue(
            gr.df_equal(
                df_res, self.model_default >> gr.ev_sinews(seed=101, df_det="nom")
            )
        )

    ## Fittings
    # --------------------------------------------------

    ## TODO

    ## Compositions
    # --------------------------------------------------

    ## TODO

    ## Transforms
    # --------------------------------------------------

    ## TODO


class TestDualVerbs(unittest.TestCase):
    """Each verb works called directly and in a pipe, under either prefix"""

    def setUp(self):
        self.md = models.make_test()
        self.df = gr.df_make(x=[1, 2, 3], y=[4, 5, 6])

    def test_aliases(self):
        """Short prefixes are the same object as long prefixes"""
        self.assertIs(gr.ev_df, gr.eval_df)
        self.assertIs(gr.tf_mutate, gr.tran_mutate)
        self.assertIs(gr.cp_function, gr.comp_function)
        self.assertIs(gr.ft_gp, gr.fit_gp)
        self.assertIs(gr.pt_auto, gr.plot_auto)

    def test_eval(self):
        df_direct = gr.ev_df(self.md, df=gr.df_make(x0=0, x1=1, x2=2))
        df_pipe = self.md >> gr.eval_df(df=gr.df_make(x0=0, x1=1, x2=2))
        # Data passed by keyword is also direct
        df_kw = gr.eval_df(model=self.md, df=gr.df_make(x0=0, x1=1, x2=2))
        self.assertTrue(gr.df_equal(df_direct, df_pipe))
        self.assertTrue(gr.df_equal(df_direct, df_kw))

    def test_tran(self):
        df_direct = gr.tf_head(self.df, 2)
        df_pipe = self.df >> gr.tran_head(2)
        self.assertTrue(gr.df_equal(df_direct, df_pipe))
        # Symbolic arguments
        df_direct = gr.tf_mutate(self.df, z=DF.x + DF.y)
        df_pipe = self.df >> gr.tran_mutate(z=DF.x + DF.y)
        self.assertTrue(gr.df_equal(df_direct, df_pipe))

    def test_two_data_args(self):
        """Verbs taking two DataFrames dispatch on the number supplied"""
        df_other = gr.df_make(x=[1, 2], w=[7, 8])
        df_direct = gr.tf_inner_join(self.df, df_other, by="x")
        df_pipe = self.df >> gr.tran_inner_join(df_other, by="x")
        self.assertTrue(gr.df_equal(df_direct, df_pipe))
        self.assertEqual(df_direct.shape, (2, 3))

        df_outer = gr.df_make(z=[0, 1])
        self.assertTrue(gr.df_equal(
            gr.tf_outer(self.df, df_outer),
            self.df >> gr.tran_outer(df_outer),
        ))
        self.assertTrue(gr.df_equal(
            gr.tran_outer(self.df, df_outer=df_outer),
            self.df >> gr.tf_outer(df_outer=df_outer),
        ))

    def test_comp(self):
        md_direct = gr.cp_bounds(gr.Model(), x=(0, 1))
        md_pipe = gr.Model() >> gr.comp_bounds(x=(0, 1))
        self.assertEqual(md_direct.domain.var, md_pipe.domain.var)

    def test_plot(self):
        df = gr.df_make(x=[1, 2, 3, 4])
        self.assertEqual(
            type(gr.pt_hists(df, out=["x"])),
            type(df >> gr.plot_hists(out=["x"])),
        )

    def test_no_shared_state(self):
        """Chaining pipes must not mutate module-level verbs"""
        _ = gr.tf_head(2) >> gr.tf_tail(1)
        self.assertEqual(gr.tf_head.chained_pipes, [])
        self.assertEqual((self.df >> gr.tf_head(2)).shape[0], 2)

    def test_wrong_data_type(self):
        with self.assertRaises(TypeError):
            self.df >> gr.ev_df(df=self.df)
        with self.assertRaises(TypeError):
            self.md >> gr.tf_head(2)


## Run tests
if __name__ == "__main__":
    unittest.main()
