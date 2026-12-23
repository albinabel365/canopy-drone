s=open('lwm_b0.py').read()
def rep(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
rep('"LWM_BETA", "1.0"','"LWM_BETA", "2.0"')
rep('eval_bumps=0, eval_steps=0,','eval_bumps=0, eval_steps=0, cause=dict(A=0, A_notD=0, B=0, C=0, D=0),')
rep('''            self.log["eval_bumps"] += int((info["collided"] & act).sum()); self.log["eval_steps"] += nact
''','''            self.log["eval_bumps"] += int((info["collided"] & act).sum()); self.log["eval_steps"] += nact
            cb = info["collided"] & act
            if cb.any():
                c = self.log["cause"]; pbb = self.lpb[cb]; dd = self.lB[cb]
                c["A"] += int((pbb >= 0.5).sum()); c["A_notD"] += int(((pbb >= 0.5) & ~dd).sum())
                c["B"] += int((pbb < 0.2).sum()); c["C"] += int(((pbb >= 0.2) & (pbb < 0.5)).sum()); c["D"] += int(dd.sum())
''')
rep('''            self.log["flights"].append((self.phase, len(self.Ncell[i]), bool(info["reached"][i])))
''','''            self.log["flights"].append((self.phase, len(self.Ncell[i]), bool(info["reached"][i])))
        if QH_ON:
            self._qh_observe(obs, actions, rewards, info, act, term)
''')
rep('''    def _phys(self, off):''','''    # ---------------- Q_H hindsight labels
    @staticmethod
    def _label_window(v):
        """v: (..., n) per-step values; label_0 = max_{k=1..n} sum_{s<k} v_s (truncated window)."""
        return np.cumsum(v, -1).max(-1)

    def _qh_push(self, rows, d, c, a, v, f):
        pos = (self.bhead[rows] + self.bcnt[rows]) % QH_H
        self.bd[rows, pos] = d; self.bc[rows, pos] = c; self.ba[rows, pos] = a; self.bv[rows, pos] = v; self.bf[rows, pos] = f
        self.bcnt[rows] += 1

    def _qh_store(self, d, c, a, y):
        n = len(y)
        if n == 0:
            return
        w = (self.qptr + np.arange(n)) % CAP
        self.qd[w] = d; self.qc[w] = c; self.qa[w] = a; self.qy[w] = y
        self.qptr = (self.qptr + n) % CAP; self.qsize = min(CAP, self.qsize + n)

    def _qh_observe(self, obs, actions, rewards, info, act, term):
        col = info["collided"]; reached = info["reached"]
        q = np.where(col, 0.0, rewards + 0.02 - 5.0 * reached)
        v = q - 1.0 * col
        rows = np.where(act)[0]
        if len(rows):
            self._qh_push(rows, obs[rows, :150], obs[rows, 150:154], actions[rows], v[rows], col[rows])
        full = np.where(self.bcnt >= QH_H)[0]
        if len(full):
            idx = (self.bhead[full][:, None] + np.arange(QH_H)[None]) % QH_H
            vv = self.bv[full[:, None], idx]
            y = self._label_window(vv)
            h = self.bhead[full]
            keep = ~self.bf[full, h]
            self._qh_store(self.bd[full, h][keep], self.bc[full, h][keep], self.ba[full, h][keep], y[keep])
            self.bhead[full] = (h + 1) % QH_H; self.bcnt[full] -= 1
        for i in np.where(term & act)[0]:
            n = int(self.bcnt[i])
            if n == 0:
                continue
            idx = (self.bhead[i] + np.arange(n)) % QH_H
            vv = self.bv[i, idx]
            ys = np.array([self._label_window(vv[j:]) for j in range(n)])
            keep = ~self.bf[i, idx]
            self._qh_store(self.bd[i, idx][keep], self.bc[i, idx][keep], self.ba[i, idx][keep], ys[keep])
            self.bcnt[i] = 0; self.bhead[i] = 0

    def _qh_update(self):
        hold = min(HOLD, self.qsize // 3); ntr = self.qsize - hold
        if ntr < 1000:
            return
        for _ in range(QH_UPD):
            off = self.rng.integers(0, ntr, BATCH)
            ph = ((0 if self.qsize < CAP else self.qptr) + off) % CAP
            x = torch.cat([torch.from_numpy(self.qd[ph].astype(np.float32)), torch.from_numpy(self.qc[ph])], 1) * self.dmask
            a = torch.from_numpy(self.qa[ph]); y = torch.from_numpy(self.qy[ph])
            sb = float(y.std())
            self.qstd = max(0.05, 0.99 * self.qstd + 0.01 * sb)
            pr = self.qh(x).gather(1, a[:, None])[:, 0]
            loss = ((pr - y / self.qstd) ** 2).mean()
            self.oq.zero_grad(); loss.backward(); self.oq.step()
        self.qupd += 1
        if self.qupd % 32 == 0:
            r2 = self._qh_r2()[0]
            self.qr2_last = r2
            if self.gate_step is None and r2 is not None and r2 > 0.10:
                self.gate_step = self.steps; self.alpha_eff = 0.7

    def _qh_r2(self):
        hold = min(HOLD, self.qsize // 3)
        if hold < 200:
            return None, None, None, None
        ph = ((0 if self.qsize < CAP else self.qptr) + np.arange(self.qsize - hold, self.qsize)) % CAP
        ar = np.arange(len(ph))
        x = torch.cat([torch.from_numpy(self.qd[ph].astype(np.float32)), torch.from_numpy(self.qc[ph])], 1)
        with torch.no_grad():
            qall = self.qh(x * self.dmask).numpy() * self.qstd
            pall = self.prog(torch.from_numpy(self.qc[ph])).numpy()
        q = qall[ar, self.qa[ph]]; pg = pall[ar, self.qa[ph]]
        y = self.qy[ph]; den = max(((y - y.mean()) ** 2).sum(), 1e-9)
        r2 = float(1 - ((q - y) ** 2).sum() / den)
        r2p = float(1 - ((pg * QH_H - y) ** 2).sum() / den)   # M_prog per-step prediction scaled by H vs same y
        return r2, r2p, float(np.abs(qall / QH_H).mean()), float(np.abs(pall).mean())

    def _phys(self, off):''')
rep('''        for _ in range(self.upd):
            ph = self._phys''','''        if QH_ON and self.qsize > 2500:
            self._qh_update()
        for _ in range(self.upd):
            ph = self._phys''')
rep('''        self.log["checkpoints"].append(dict(step=s, bump_auc=auc, prog_r2=r2, bump_rate=br))''','''        ck = dict(step=s, bump_auc=auc, prog_r2=r2, bump_rate=br)
        if QH_ON:
            a_, b_, c_, d_ = self._qh_r2()
            ck.update(qh_r2=a_, prog_as_predictor_r2=b_, mean_abs_qhat_over_H=c_, mean_abs_prog_hat=d_, gate_step=self.gate_step)
        self.log["checkpoints"].append(ck)''')
rep('        out["flights"] = None\n','        out["flights"] = [[f[0], f[1], f[2]] for f in fl]\n        out["gate_step"] = getattr(self, "gate_step", None)\n')
open('lwm_b0.py','w').write(s)
