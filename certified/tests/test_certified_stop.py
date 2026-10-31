"""Analytic posterior and actual geometry-to-sampling integration tests."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
import numpy as np
from entquery_geometry_certificate import GeometryAuditor
from entquery_extended_runtime import DEFAULTS,NoiseStop,risk_stages


class CertificationTests(unittest.TestCase):
    def setUp(self):
        self.C=np.array([[1,0,0,0],[0,1,0,0]],dtype=float)

    def test_analytic_posterior_bounds_and_rejection(self):
        audit=GeometryAuditor(self.C);theta=Fraction.from_float(.05);r=theta/(1-theta)
        for count in [0,1,2,3]:
            result=audit.certify(0,[(0,1,count,0)] if count else [],.05)
            truth=1/(1+r**count) if count else Fraction(1,2)
            self.assertLessEqual(Fraction(result['posterior_lower']),truth)
            self.assertGreaterEqual(Fraction(result['posterior_upper']),truth)
            self.assertEqual(result['certified'],count>=2)

    def test_untrusted_hints_can_be_empty_or_incorrect(self):
        audit=GeometryAuditor(self.C)
        with patch.object(audit,'_hints',return_value=[]):a=audit.certify(0,[(0,1,2,0)],.05)
        with patch.object(audit,'_hints',return_value=[0]):b=audit.certify(0,[(0,1,2,0)],.05)
        self.assertEqual(a['posterior_lower'],b['posterior_lower'])

    def test_zero_and_unit_posterior(self):
        audit=GeometryAuditor(np.array([[0,0,0,0],[1,1,1,1]],dtype=float))
        self.assertEqual(audit.certify(0,[],.05)['posterior_upper'],'0')
        self.assertTrue(audit.certify(1,[],.05)['certified'])

    def test_fail_closed_on_budget_or_unsupported_input(self):
        with self.assertRaises(TimeoutError):GeometryAuditor(self.C).certify(0,[(0,1,2,0)],.05,budget_s=0)
        with self.assertRaises(TimeoutError):GeometryAuditor(self.C).certify(0,[(0,1,2,0)],.05,max_cells=1)
        with self.assertRaises(NotImplementedError):GeometryAuditor(np.eye(2))
        with self.assertRaises(NotImplementedError):GeometryAuditor(np.ones((2,4))).certify(0,[],.05)
        bad=self.C.copy();bad[0,0]=np.nextafter(1.,2.)
        with self.assertRaises(ValueError):GeometryAuditor(bad)

    def test_runtime_geometry_continue_return_and_real_sampling_fallback(self):
        binary=ROOT/'build/rejection_auditor'
        self.assertTrue(binary.exists(),'Run python3 certified/build.py first')
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory);stages,_=risk_stages(directory/'risk',.01)
            cpath=directory/'C.txt';np.savetxt(cpath,self.C,header='2 4',comments='')
            rows=[dict(pa=0,pb=1,plus=1)]*3
            def stop(name,**changes):
                return NoiseStop(binary,stages,self.C,cpath,directory/name,12345,dict(DEFAULTS,**changes))
            current=stop('geometry')
            result=current.check(dict(bank_min=.999,winner=0),rows[:1])
            self.assertEqual(result['action'],'continue')
            self.assertEqual(result['audit']['status'],'posterior_below_threshold')
            result=current.check(dict(bank_min=.999,winner=0),rows)
            self.assertEqual(result['action'],'return')
            self.assertEqual(result['audit']['method'],'exact_geometry')
            with self.assertRaises(RuntimeError):current.check(dict(bank_min=.999,winner=0),rows)
            fallback=stop('fallback',geometry_budget_s=0).check(dict(bank_min=.999,winner=0),rows)
            control=stop('control',certification='sampling').check(dict(bank_min=.999,winner=0),rows)
            self.assertEqual(fallback['action'],'return');self.assertEqual(control['action'],'return')
            self.assertEqual(fallback['audit']['geometry']['status'],'geometry_fallback')
            self.assertEqual(fallback['audit']['advances'][-1]['checkpoints'],control['audit']['advances'][-1]['checkpoints'])
            self.assertEqual(fallback['audit']['advances'][-1]['attempts'],control['audit']['advances'][-1]['attempts'])
            c2=directory/'C2.txt';np.savetxt(c2,np.eye(2),header='2 2',comments='')
            gas=NoiseStop(binary,stages,np.eye(2),c2,directory/'two_dimensional',12345,dict(DEFAULTS))
            result=gas.check(dict(bank_min=.999,winner=0),rows)
            self.assertEqual(result['action'],'return');self.assertIsNone(result['audit']['geometry'])


if __name__=='__main__':unittest.main()
