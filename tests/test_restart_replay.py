"""Restarted inference fixtures and exact alpha-spending arithmetic."""
from fractions import Fraction
from itertools import permutations,product
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_restart_replay import epoch_alpha,replay_run


def source(history,N=6,F=3,truth=5):
    last=history[-1] if history else {'revealed':0,'random':0,'exact':0,'found':0,'upper':N}
    return {'workload':'fixture','kind':'components','seed':1,'target':.95,'initial':F,
        'frame_size':N,'truth':truth,'history':history,'upper':last['upper'],
        'revealed':last['revealed'],'samples':last['random'],'exact_slots':last['exact']}


class RestartTests(unittest.TestCase):
    def test_harmonic_spending(self):
        spent=Fraction(0);delta=Fraction(1,20)
        for index in range(1000):
            spent+=epoch_alpha(.05,index)
            self.assertEqual(spent,delta*(index+1)/(index+2))
            self.assertLess(spent,delta)

    def test_pure_exact_and_initial_zero_audit(self):
        history=[{'revealed':2,'random':0,'exact':2,'found':1,'upper':5},
                 {'revealed':6,'random':0,'exact':6,'found':2,'upper':2}]
        result=replay_run(source(history),include_trajectory=True)
        self.assertEqual(result['epochs_used'],0)
        self.assertEqual(result['allocated_error'],0)
        self.assertEqual(result['final_restart_lower'],1)
        self.assertEqual(result['first_restart_certificate_revealed'],6)
        zero=replay_run(source([],N=1,F=100,truth=100))
        self.assertEqual(zero['first_restart_certificate_revealed'],0)
        self.assertEqual(zero['epochs_used'],0)

    def test_only_used_random_epochs_spend(self):
        history=[{'revealed':1,'random':0,'exact':1,'found':0,'upper':6},
            {'revealed':2,'random':0,'exact':2,'found':0,'upper':5},
            {'revealed':3,'random':1,'exact':2,'found':0,'upper':4},
            {'revealed':4,'random':2,'exact':2,'found':1,'upper':4},
            {'revealed':5,'random':2,'exact':3,'found':1,'upper':3},
            {'revealed':6,'random':3,'exact':3,'found':1,'upper':2},
            {'revealed':7,'random':3,'exact':4,'found':2,'upper':2}]
        result=replay_run(source(history,N=7),include_trajectory=True)
        self.assertEqual([r['epochs_used'] for r in result['trajectory']],[0,0,1,1,1,2,2])
        self.assertAlmostEqual(result['allocated_error'],float(Fraction(1,30)))
        self.assertEqual(result['final_restart_upper'],2)

    def test_two_epoch_exhaustive_small_population_coverage(self):
        # A uniform first index, one exact lowest-remaining reveal, then a
        # second uniform epoch. Enumerate every possible uniform index order.
        N=5;delta=Fraction(1,5)
        for labels in product((0,1),repeat=N):
            M=sum(labels);failure=Fraction(0)
            for first in range(N):
                remaining=[i for i in range(N) if i!=first]
                exact=remaining.pop(0)
                for rest in permutations(remaining):
                    history=[];T=R=D=S=0
                    for kind,index in [('random',first),('exact',exact)]+[('random',i) for i in rest]:
                        T+=1;S+=labels[index]
                        if kind=='random':R+=1
                        else:D+=1
                        history.append({'revealed':T,'random':R,'exact':D,'found':S,'upper':S+N-T})
                    run=replay_run(source(history,N=N,F=0,truth=M),delta=float(delta),include_trajectory=True)
                    if any(r['restart_upper']<M for r in run['trajectory']):
                        failure+=Fraction(1,N*6)
            self.assertLessEqual(failure,delta)


if __name__=='__main__':unittest.main()
