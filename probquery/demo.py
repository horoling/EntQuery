"""ProbQuery on a finite prior. Each row of U has the same prior weight."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src/EntQuery/unified'))
import entquery_unified as eu


class FinitePrior(eu.ReferenceBackend):
    def __init__(self, C, U, config):
        super().__init__(C, U, config)
        self.initial = self.mass()

    def pool(self, trace, need_information=False):
        m = self.mass()
        eligible = m > (.01*self.initial if self.config.theta else 0)
        pairs = eu.pool_pairs(m, self.ids, self.asked, self.config.top_k, active=eligible)
        return [self._row(a,b) for a,b in pairs]

    def _row(self, a, b):
        row = super()._row(a,b)
        if self.config.theta:
            plus = np.bincount(self.local, weights=self.weights*(self.utility(a)>=self.utility(b)),
                               minlength=len(self.ids))
            m = self.mass()
            joint, _ = eu.joint_answer_masses(m, plus, self.config.theta)
            row['mass'] = float(np.abs(joint - m*joint.sum()).sum())
        return row

    def candidate_masses(self, a, b):
        return self.mass()[np.searchsorted(self.ids, [a,b])]

    def mass_guard_threshold(self):
        return eu.mass_guard_threshold(self.config.delta,self.represented,self.config.guard_scale)


def solve(C, U, theta, delta, answer):
    config = eu.UnifiedConfig(theta=theta, delta=delta, weight=1., M=len(U),
                              score='mass' if theta else 'mixture', guard=bool(theta),
                              guard_rule='mass' if theta else 'information', guard_scale=.01 if theta else 1.)
    return eu.run_session(FinitePrior(C,U,config),config,answer)


if __name__ == '__main__':
    C = np.eye(3)
    U = np.array([[.6,.3,.1],[.6,.1,.3],[.1,.6,.3],[.3,.1,.6]])
    for rate, tolerance in [(0.,0.),(.05,.01)]:
        answer = eu.simulated_user(C @ U[2], [False]*120)
        result = solve(C,U,rate,tolerance,answer)
        print('theta',rate,'returned',result['returned'],'rounds',result['Q'])
        assert result['returned']==1
