import React from 'react';
import {AbsoluteFill, Easing, interpolate, useCurrentFrame} from 'remotion';
import {C, Count, Kicker, clamp, fmt, signed, useLayout, usePop, useSpan} from './kit';

type Any = any;
export type SceneProps = {facts: Any; cards: Record<string, Any>; player: string; text: string; total: number};

const Page: React.FC<{title?: string; children: React.ReactNode; gap?: number}> = ({title, children, gap = 30}) => {
  const {u, tall} = useLayout();
  return (
    <AbsoluteFill style={{padding: tall ? '17% 6% 38%' : '7% 8% 10.5%', display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: gap * u, color: C.ink}}>
      {title ? <Kicker>{title}</Kicker> : null}
      {children}
    </AbsoluteFill>
  );
};

const Headline: React.FC<SceneProps> = ({text, facts}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const words = (text || `Gameweek ${facts.gameweek}`).split(' ');
  return (
    <Page>
      <div style={{font: `900 ${(tall ? 150 : 168) * u}px Display`, lineHeight: 1.02, letterSpacing: '-0.03em', display: 'flex', flexWrap: 'wrap', gap: `0 ${40 * u}px`}}>
        {words.map((w, i) => {
          const p = interpolate(frame, [i * 4, i * 4 + 12], [0, 1], {...clamp, easing: Easing.out(Easing.back(1.7))});
          return <span key={i} style={{display: 'inline-block', opacity: Math.min(1, p * 2), transform: `translateY(${(1 - p) * 90 * u}px) rotate(${(1 - p) * 7}deg)`, color: /\d/.test(w) ? C.good : C.ink}}>{w}</span>;
        })}
      </div>
      <div style={{height: 12 * u, width: `${100 * useSpan(60, 0.3, 1) * 0.42}%`, background: C.model, borderRadius: 6}} />
    </Page>
  );
};

const Result: React.FC<SceneProps> = ({facts, player, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const p = facts.last_week.players.find((x: Any) => x.name === player) ?? facts.last_week.biggest_miss;
  const land = Math.min(46, Math.round(total * 0.3));
  const slam = usePop(land, 9);
  const since = frame - land;
  const shake = since >= 0 && since < 14 ? Math.sin(since * 2.6) * (14 - since) * 1.5 * u : 0;
  const beat = p.actual >= p.predicted;
  const max = Math.max(p.range_high, p.actual, 8) * 1.08;
  const bar = useSpan(total, 0.42, 0.6);
  const dot = usePop(Math.round(total * 0.6), 10);
  const big = (tall ? 250 : 290) * u;
  return (
    <Page title={`${p.name}, ${p.team}, ${p.venue === 'home' ? 'v' : 'at'} ${p.opponent}${p.captain ? ' (captain)' : ''}`}>
      <div style={{display: 'flex', alignItems: 'flex-end', gap: 70 * u, transform: `translate(${shake}px, ${shake * 0.6}px)`}}>
        <div>
          <div style={{font: `900 ${big}px Display`, lineHeight: 0.95, color: C.ink2, letterSpacing: '-0.04em'}}><Count to={p.predicted} dp={1} /></div>
          <div style={{font: `500 ${40 * u}px Body`, color: C.ink2}}>model said</div>
        </div>
        <div style={{opacity: Math.min(1, slam * 2), transform: `scale(${3 - 2 * slam})`, transformOrigin: 'left bottom'}}>
          <div style={{font: `900 ${big * 1.25}px Display`, lineHeight: 0.92, color: beat ? C.good : C.bad, letterSpacing: '-0.05em'}}>{p.actual}</div>
          <div style={{font: `500 ${40 * u}px Body`, color: C.ink2}}>he scored</div>
        </div>
      </div>
      <div style={{position: 'relative', height: 120 * u, marginTop: 30 * u, opacity: bar > 0 ? 1 : 0}}>
        <div style={{position: 'absolute', top: 26 * u, left: 0, right: 0, height: 8 * u, background: C.panel2, borderRadius: 4}} />
        <div style={{position: 'absolute', top: 16 * u, left: `${(100 * p.range_low) / max}%`, width: `${(100 * bar * (p.range_high - p.range_low)) / max}%`, height: 28 * u, background: C.model, borderRadius: 14}} />
        <div style={{position: 'absolute', top: 60 * u, left: `${(100 * p.range_low) / max}%`, font: `500 ${30 * u}px Body`, color: C.ink2, opacity: bar}}>model's likely range, {fmt(p.range_low)} to {fmt(p.range_high)}</div>
        <div style={{position: 'absolute', top: 6 * u, left: `calc(${(100 * p.actual) / max}% - ${24 * u}px)`, width: 48 * u, height: 48 * u, boxSizing: 'border-box', borderRadius: 99, background: C.ink, border: `${7 * u}px solid ${beat ? C.good : C.bad}`, transform: `scale(${dot})`}} />
      </div>
    </Page>
  );
};

const LastWeek: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const rows = [...facts.last_week.players];
  const max = Math.max(...rows.map((r: Any) => Math.max(r.actual, r.predicted)));
  const step = Math.max(3, (total * 0.55) / rows.length);
  return (
    <Page title={`Gameweek ${facts.last_gameweek}: the model's team`} gap={24}>
      <div style={{display: 'flex', gap: 40 * u, font: `500 ${28 * u}px Body`, color: C.ink2, alignItems: 'center'}}>
        <span style={{display: 'flex', gap: 12 * u, alignItems: 'center'}}><i style={{width: 34 * u, height: 18 * u, background: C.model, borderRadius: 4}} />scored</span>
        <span style={{display: 'flex', gap: 12 * u, alignItems: 'center'}}><i style={{width: 6 * u, height: 30 * u, background: C.ink}} />predicted</span>
      </div>
      <div style={{display: 'flex', flexDirection: 'column', gap: (tall ? 14 : 10) * u}}>
        {rows.map((r: Any, i: number) => {
          const t = interpolate(frame, [6 + i * step, 6 + i * step + 16], [0, 1], {...clamp, easing: Easing.out(Easing.cubic)});
          return (
            <div key={r.name} style={{display: 'flex', alignItems: 'center', height: (tall ? 74 : 50) * u, opacity: Math.min(1, t * 3), transform: `translateX(${(1 - t) * -40 * u}px)`}}>
              <div style={{width: tall ? '34%' : '19%', font: `700 ${34 * u}px Display`, whiteSpace: 'nowrap'}}>{r.name}{r.captain ? ' (C)' : ''}</div>
              <div style={{flex: 1, position: 'relative', height: '78%'}}>
                <div style={{position: 'absolute', inset: 0, width: `${(t * 92 * r.actual) / max}%`, background: C.model, borderRadius: `0 ${6 * u}px ${6 * u}px 0`}} />
                <div style={{position: 'absolute', top: -4 * u, bottom: -4 * u, left: `${(92 * r.predicted) / max}%`, width: 6 * u, background: C.ink, boxShadow: `0 0 0 ${2 * u}px ${C.bg}`, opacity: t}} />
              </div>
              <div style={{width: 150 * u, textAlign: 'right', font: `900 ${38 * u}px Display`, color: r.difference >= 0 ? C.good : C.bad}}>{signed(r.difference)}</div>
            </div>
          );
        })}
      </div>
    </Page>
  );
};

const RunningTotal: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const weeks = facts.running_total.weeks;
  const t = useSpan(total, 0.05, 0.72);
  const W = 1000, H = tall ? 900 : 365;
  const series = [
    {key: 'predicted', label: 'Predicted', color: C.ink}, {key: 'actual', label: 'Actual', color: C.model}, {key: 'average', label: 'Average', color: C.average, dash: '3 14'},
  ].map((s: {key: string; label: string; color: string; dash?: string}) => { let sum = 0; return {...s, pts: [0, ...weeks.map((w: Any) => (sum += w[s.key] ?? 0))]}; });
  const max = Math.max(...series.flatMap((s) => s.pts)) * 1.04;
  const at = t * weeks.length;
  const x = (i: number) => (i / weeks.length) * W * 0.8;
  const y = (v: number) => H - (v / max) * H;
  const heads = series.map((s) => { const i = Math.min(weeks.length - 1, Math.floor(at)); return {...s, value: s.pts[i] + (s.pts[i + 1] - s.pts[i]) * (at - i)}; });
  // Keep end labels from overlapping: sort by height, then push apart.
  const slots: Record<string, number> = {};
  let floor = -Infinity;
  [...heads].sort((a, b) => y(a.value) - y(b.value)).forEach((h) => { floor = Math.max(y(h.value), floor + (tall ? 70 : 42)); slots[h.key] = floor; });
  const push = Math.max(0, floor - H - 10);
  return (
    <Page title={`The model's team: predicted v actual, ${weeks.length} gameweeks`}>
      <svg viewBox={`-10 -40 ${W + 20} ${H + 90}`} style={{width: '100%', overflow: 'visible'}}>
        {Array.from({length: 6}, (_, i) => i * (max > 1000 ? 500 : 200)).filter((v) => v < max).map((v) => (
          <g key={v}><line x1={0} x2={W * 0.8} y1={y(v)} y2={y(v)} stroke={C.line} strokeWidth={1.5} /><text x={0} y={y(v) - 7} fill={C.muted} style={{font: '500 17px Body'}}>{v || ''}</text></g>
        ))}
        {weeks.map((w: Any, i: number) => (i % (tall ? 2 : 1) ? null : <text key={w.gw} x={x(i + 1)} y={H + 34} textAnchor="middle" fill={C.muted} style={{font: '500 17px Body'}}>GW{w.gw}</text>))}
        {heads.map((s) => {
          const whole = Math.floor(at);
          const d = s.pts.slice(0, whole + 1).map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join('') + `L${x(at)},${y(s.value)}`;
          return (
            <g key={s.key}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={s.dash ? 4 : 6} strokeDasharray={s.dash} strokeLinejoin="round" strokeLinecap="round" />
              <circle cx={x(at)} cy={y(s.value)} r={10} fill={s.color} stroke={C.bg} strokeWidth={3} />
              <text x={x(at) + 22} y={slots[s.key] - push + 10} fill={C.ink} style={{font: `900 ${tall ? 42 : 32}px Display`}}>{Math.round(s.value)}
                <tspan dx={9} fill={C.ink2} style={{font: `500 ${tall ? 30 : 22}px Body`}}>{s.label}</tspan></text>
            </g>
          );
        })}
      </svg>
    </Page>
  );
};

const CaptainChart: React.FC<SceneProps> = ({facts, total, player}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const rows = facts.captain.top_5;
  const max = Math.max(...rows.map((r: Any) => r.range_high)) * 1.04;
  const reveal = Math.round(total * 0.62);
  // Only the player named by the script lights up, so the chart cannot give away the pick early.
  const pick = usePop(reveal, 10) * (player ? 1 : 0);
  return (
    <Page title={`Captain options, gameweek ${facts.gameweek}`}>
      <div style={{display: 'flex', flexDirection: 'column', gap: 26 * u}}>
        {rows.map((r: Any, i: number) => {
          const t = interpolate(frame, [6 + i * total * 0.09, 24 + i * total * 0.09], [0, 1], {...clamp, easing: Easing.out(Easing.cubic)});
          const chosen = r.name === player;
          return (
            <div key={r.name} style={{display: 'flex', alignItems: 'center', gap: 20 * u, opacity: Math.min(1, t * 3) * (chosen ? 1 : 1 - 0.6 * pick), transform: chosen ? `translateX(${18 * pick * u}px)` : undefined}}>
              <div style={{width: tall ? '36%' : '24%'}}>
                <div style={{font: `900 ${46 * u}px Display`, whiteSpace: 'nowrap'}}>{r.name}</div>
                <div style={{font: `500 ${25 * u}px Body`, color: C.ink2, whiteSpace: 'nowrap'}}>{r.venue === 'home' ? 'v' : 'at'} {r.opponent}</div>
              </div>
              <div style={{flex: 1, position: 'relative', height: 58 * u}}>
                <div style={{position: 'absolute', top: '44%', height: '12%', left: `${(100 * r.range_low) / max}%`, width: `${(100 * t * (r.range_high - r.range_low)) / max}%`, background: C.line, borderRadius: 9}} />
                <div style={{position: 'absolute', top: '12%', height: '76%', width: `${(100 * t * r.predicted) / max}%`, background: chosen && frame >= reveal ? C.pick : C.model, borderRadius: `0 ${6 * u}px ${6 * u}px 0`}} />
              </div>
              <div style={{width: 110 * u, font: `900 ${50 * u}px Display`, textAlign: 'right'}}>{r.predicted.toFixed(1)}</div>
            </div>
          );
        })}
      </div>
      <div style={{font: `500 ${26 * u}px Body`, color: C.ink2}}>Bar: predicted points. Thin line: likely range.</div>
    </Page>
  );
};

const CaptainRecord: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const r = facts.captain_record;
  const bars = [['Model\'s top pick', r.model_top_pick_points, C.model], ['Most-owned player', r.most_owned_player_points, C.average], ['Best possible', r.best_possible_points, C.muted]] as [string, number, string][];
  return (
    <Page title={`Captain points over ${r.weeks} gameweeks, before doubling`}>
      <div style={{display: 'flex', alignItems: 'flex-end', gap: (tall ? 34 : 80) * u, height: (tall ? 900 : 640) * u}}>
        {bars.map(([label, v, color], i) => {
          const start = 6 + i * total * 0.2;
          const t = interpolate(frame, [start, start + 26], [0, 1], {...clamp, easing: Easing.out(Easing.cubic)});
          return (
            <div key={label} style={{flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'flex-end', height: '100%', opacity: Math.min(1, t * 4)}}>
              <div style={{font: `900 ${110 * u}px Display`}}><Count to={v} delay={start} frames={26} /></div>
              <div style={{height: `${(66 * t * v) / r.best_possible_points}%`, background: color, borderRadius: `${8 * u}px ${8 * u}px 0 0`}} />
              <div style={{font: `500 ${30 * u}px Body`, color: C.ink2, paddingTop: 14 * u, minHeight: 80 * u}}>{label}</div>
            </div>
          );
        })}
      </div>
    </Page>
  );
};

const Card: React.FC<{p: Any; accent: string; size?: number}> = ({p, accent, size = 1}) => {
  const {u: base} = useLayout();
  const u = base * size;
  const stats = [['Price', p.price === undefined ? '-' : `£${fmt(p.price)}m`], ['Owned by', p.owned_pct === undefined ? '-' : `${fmt(p.owned_pct)}%`], ['8+ points', p.chance_of_8_plus_pct === undefined ? '-' : `${p.chance_of_8_plus_pct}%`], ['Next 5', p.predicted_next_5 === undefined ? '-' : fmt(p.predicted_next_5)]];
  return (
    <div style={{background: C.panel, borderRadius: 34 * u, padding: 48 * u, border: `${4 * u}px solid ${accent}`, boxShadow: `0 ${30 * u}px ${90 * u}px rgba(0,0,0,.5)`}}>
      <div style={{font: `900 ${92 * u}px Display`, letterSpacing: '-0.03em', lineHeight: 1, whiteSpace: 'nowrap'}}>{p.name}</div>
      <div style={{font: `500 ${34 * u}px Body`, color: C.ink2, margin: `${14 * u}px 0 ${26 * u}px`}}>{p.team}{p.opponent ? `, ${p.venue === 'home' ? 'home to' : 'away at'} ${p.opponent}` : ''}</div>
      <div style={{display: 'flex', alignItems: 'baseline', gap: 20 * u}}>
        <div style={{font: `900 ${190 * u}px Display`, lineHeight: 0.95, letterSpacing: '-0.04em'}}><Count to={p.predicted ?? 0} dp={1} delay={8} /></div>
        <div style={{font: `500 ${34 * u}px Body`, color: C.ink2}}>predicted points</div>
      </div>
      <div style={{display: 'grid', gridTemplateColumns: 'repeat(4, auto)', gap: 30 * u, marginTop: 34 * u, justifyContent: 'space-between'}}>
        {stats.map(([k, v]) => <div key={k}><div style={{font: `700 ${46 * u}px Display`}}>{v}</div><div style={{font: `500 ${24 * u}px Body`, color: C.muted}}>{k}</div></div>)}
      </div>
    </div>
  );
};

const Player: React.FC<SceneProps> = ({cards, player, text, facts}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const flip = usePop(0, 15);
  const p = cards[player] ?? facts.captain.pick;
  const line = usePop(20);
  return (
    <AbsoluteFill style={{display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 34 * u, padding: tall ? '0 0 22%' : '0 0 5%', perspective: 1600, color: C.ink}}>
      <div style={{width: (tall ? 960 : 1060) * u, transform: `rotateY(${(1 - flip) * -95 + 5 * Math.sin(frame / 34)}deg) rotateX(${2.5 * Math.cos(frame / 41)}deg)`}}><Card p={p} accent={C.model} /></div>
      {text ? <div style={{font: `900 ${60 * u}px Display`, opacity: line, transform: `translateY(${(1 - line) * 30}px)`, textAlign: 'center', padding: '0 6%'}}>{text}</div> : null}
    </AbsoluteFill>
  );
};

const Transfer: React.FC<SceneProps> = ({facts, player, total}) => {
  const {u, tall} = useLayout();
  const moves = facts.transfers.moves;
  const go = usePop(Math.round(total * 0.3), 15);
  if (!moves.length) return <Headline {...({facts, text: 'No changes this week', cards: {}, player, total} as SceneProps)} />;
  const m = moves.find((x: Any) => x.in.name === player || x.out.name === player) ?? moves[0];
  const dim = 1 - 0.45 * go;
  return (
    <AbsoluteFill style={{color: C.ink, display: 'flex', flexDirection: tall ? 'column' : 'row', alignItems: 'center', justifyContent: 'center', gap: 60 * u, padding: tall ? '0 0 24%' : '0 0 5%'}}>
      <div style={{width: 760 * u, opacity: dim, transform: `scale(${1 - 0.1 * go}) rotate(${-3 * go}deg)`}}><Card p={m.out} accent={C.bad} size={0.72} /><Tag color={C.bad}>Out</Tag></div>
      <div style={{width: 760 * u, opacity: go, transform: `translate${tall ? 'Y' : 'X'}(${(1 - go) * 700 * u}px) scale(${0.9 + 0.13 * go})`}}><Card p={m.in} accent={C.good} size={0.72} /><Tag color={C.good}>In</Tag></div>
    </AbsoluteFill>
  );
};
const Tag: React.FC<{color: string; children: React.ReactNode}> = ({color, children}) => {
  const {u} = useLayout();
  return <div style={{font: `900 ${50 * u}px Display`, color, textAlign: 'center', marginTop: 18 * u}}>{children}</div>;
};

const ModelTeam: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const eleven = facts.model_team.squad.filter((p: Any) => p.starter);
  let n = 0;
  return (
    <Page title={`The model's team, gameweek ${facts.gameweek}`} gap={18}>
      <div style={{perspective: 1500, flex: tall ? undefined : 1, height: tall ? 1000 * u : undefined}}>
        <div style={{height: '100%', transform: `rotateX(${14 - 5 * useSpan(total, 0, 1)}deg)`, transformOrigin: 'bottom', borderRadius: 24 * u, border: `${3 * u}px solid #3f7d5c`,
          background: 'repeating-linear-gradient(#1c4a33 0 12.5%, #20543a 12.5% 25%)', display: 'flex', flexDirection: 'column', justifyContent: 'space-around', padding: 16 * u}}>
          {['GK', 'DEF', 'MID', 'FWD'].map((pos) => (
            <div key={pos} style={{display: 'flex', justifyContent: 'space-evenly'}}>
              {eleven.filter((p: Any) => p.position === pos).map((p: Any) => {
                const d = 6 + n++ * Math.min(6, total * 0.04);
                const t = interpolate(frame, [d, d + 12], [0, 1], {...clamp, easing: Easing.out(Easing.back(1.6))});
                const cap = p.captain;
                return (
                  <div key={p.name} style={{textAlign: 'center', opacity: Math.min(1, t * 2), transform: `translateY(${(1 - t) * -160 * u}px)`, minWidth: 170 * u}}>
                    <div style={{display: 'inline-block', background: cap ? C.pick : C.ink, color: C.bg, borderRadius: 12 * u, padding: `${6 * u}px ${18 * u}px`, font: `900 ${44 * u}px Display`}}>{p.predicted.toFixed(1)}</div>
                    <div style={{font: `700 ${27 * u}px Display`, marginTop: 5 * u}}>{p.name}{cap ? ' (C)' : ''}</div>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </Page>
  );
};

// ---- Video 1: how it was built ----
const useStagger = (i: number, total: number, spread = 0.09) => usePop(6 + Math.round(i * total * spread), 14);

const Rise: React.FC<{i: number; total: number; spread?: number; style?: React.CSSProperties; children: React.ReactNode}> = ({i, total, spread, style, children}) => {
  const t = useStagger(i, total, spread);
  const {u} = useLayout();
  return <div style={{...style, opacity: Math.min(1, t * 2) * ((style?.opacity as number) ?? 1), transform: `translateY(${(1 - t) * 70 * u}px) ${style?.transform ?? ''}`}}>{children}</div>;
};

const STEP_LINES: Record<string, string> = {Data: 'every match, last season and this', Signals: 'what matters for each player', Forecast: 'one model per position', Squad: 'best 15 for £100m'};
const BuildSteps: React.FC<SceneProps> = ({facts, player, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const steps = facts.how_we_built_it.steps;
  const lit = usePop(Math.round(total * (player ? 0.12 : 0.6)), 14);
  return (
    <Page title="How the model works" gap={60}>
      <div style={{display: 'flex', flexDirection: tall ? 'column' : 'row', gap: 34 * u, alignItems: 'stretch'}}>
        {steps.map((s: Any, i: number) => {
          const on = s.name === player;
          return (
            <Rise key={s.name} i={player ? i * 0.15 : i} total={total} spread={0.12} style={{flex: 1, position: 'relative', background: on ? C.model : C.panel, borderRadius: 30 * u, padding: `${44 * u}px ${36 * u}px`, border: `${3 * u}px solid ${on ? C.good : C.line}`, opacity: player && !on ? 1 - 0.55 * lit : 1, transform: on ? `scale(${1 + 0.05 * lit})` : ''}}>
              <div style={{font: `900 ${96 * u}px Display`, color: on ? C.ink : C.good, lineHeight: 1}}>{i + 1}</div>
              <div style={{font: `900 ${62 * u}px Display`, marginTop: 18 * u}}>{s.name}</div>
              <div style={{font: `500 ${32 * u}px Body`, color: on ? C.ink : C.ink2, marginTop: 14 * u, lineHeight: 1.3}}>{STEP_LINES[s.name]}</div>
            </Rise>
          );
        })}
      </div>
      <div style={{position: 'relative', overflow: 'hidden', height: 8 * u, background: C.panel2, borderRadius: 9}}>
        <div style={{position: 'absolute', height: '100%', width: '16%', left: `${(frame * 0.9) % 118 - 17}%`, background: C.good, borderRadius: 9}} />
      </div>
    </Page>
  );
};

const Numbers: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const b = facts.how_we_built_it;
  const tiles = [[b.past_performances_learned_from, 'past performances to learn from'], [b.signals_per_player, 'signals for every player'], [b.players_forecast, 'players forecast'], [b.gameweeks_ahead, 'gameweeks ahead']] as [number, string][];
  const frame = useCurrentFrame();
  return (
    <Page>
      <div style={{display: 'grid', gridTemplateColumns: '1fr 1fr', gap: (tall ? 50 : 44) * u}}>
        {tiles.map(([n, label], i) => {
          const start = 6 + i * total * 0.18;
          const t = interpolate(frame, [start, start + 30], [0, 1], {...clamp, easing: Easing.out(Easing.cubic)});
          return (
            <Rise key={label} i={i} total={total} spread={0.18} style={{background: C.panel, borderRadius: 30 * u, padding: `${36 * u}px ${44 * u}px`, borderLeft: `${10 * u}px solid ${C.model}`}}>
              <div style={{font: `900 ${(tall ? 110 : 150) * u}px Display`, lineHeight: 1, letterSpacing: '-0.04em', fontVariantNumeric: 'tabular-nums'}}>{Math.round(n * t).toLocaleString('en-GB')}</div>
              <div style={{font: `500 ${36 * u}px Body`, color: C.ink2, marginTop: 12 * u}}>{label}</div>
            </Rise>
          );
        })}
      </div>
    </Page>
  );
};

const Signals: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  return (
    <Page title="What it looks at for every player" gap={40}>
      <div style={{display: 'grid', gridTemplateColumns: tall ? '1fr 1fr' : 'repeat(4, 1fr)', gap: 28 * u}}>
        {facts.how_we_built_it.signal_groups.map((g: Any, i: number) => (
          <Rise key={g.name} i={i} total={total} spread={0.085} style={{background: C.panel, borderRadius: 24 * u, padding: `${38 * u}px ${30 * u}px`, borderTop: `${8 * u}px solid ${C.model}`, minHeight: 220 * u}}>
            <div style={{font: `900 ${50 * u}px Display`}}>{g.name}</div>
            <div style={{font: `500 ${30 * u}px Body`, color: C.ink2, marginTop: 14 * u, lineHeight: 1.35}}>{g.examples}</div>
          </Rise>
        ))}
      </div>
    </Page>
  );
};

const Experiments: React.FC<SceneProps> = ({facts, player, total}) => {
  const {u, tall} = useLayout();
  const all = facts.how_we_built_it.experiments;
  const column = (kept: boolean, offset: number) => (
    <div style={{flex: 1}}>
      <Rise i={offset} total={total} style={{font: `900 ${54 * u}px Display`, color: kept ? C.good : C.bad, marginBottom: 26 * u}}>{kept ? '✓ Kept' : '✕ Dropped'}</Rise>
      {all.filter((e: Any) => e.kept === kept).map((e: Any, i: number) => (
        <Rise key={e.idea} i={offset + i + 1} total={total} style={{background: C.panel, borderRadius: 20 * u, padding: `${30 * u}px ${34 * u}px`, marginBottom: 20 * u, font: `700 ${42 * u}px Display`, borderLeft: `${8 * u}px solid ${kept ? C.good : C.bad}`}}>{e.idea}</Rise>
      ))}
    </div>
  );
  return <Page title="Every idea has to pass a test"><div style={{display: 'flex', flexDirection: tall ? 'column' : 'row', gap: 60 * u}}>{column(true, 0)}{column(false, 4)}</div></Page>;
};

const Scoreboard: React.FC<SceneProps> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  const a = usePop(6), b = usePop(Math.round(total * 0.35), 12);
  const box: React.CSSProperties = {flex: 1, borderRadius: 36 * u, padding: `${50 * u}px 0`, textAlign: 'center'};
  const big: React.CSSProperties = {font: `900 ${(tall ? 230 : 280) * u}px Display`, lineHeight: 1, letterSpacing: '-0.05em'};
  return (
    <Page title={`Gameweek ${facts.gameweek}: the model's team`} gap={50}>
      <div style={{display: 'flex', flexDirection: tall ? 'column' : 'row', gap: 50 * u}}>
        <div style={{...box, background: C.panel, border: `${5 * u}px solid ${C.ink2}`, opacity: a, transform: `scale(${0.85 + 0.15 * a})`}}>
          <div style={{font: `900 ${50 * u}px Display`, color: C.ink2}}>PREDICTED</div>
          <div style={big}><Count to={facts.model_team.predicted_total} dp={1} delay={8} frames={36} /></div>
        </div>
        <div style={{...box, background: C.panel, border: `${5 * u}px dashed ${C.good}`, opacity: b, transform: `scale(${0.85 + 0.15 * b})`}}>
          <div style={{font: `900 ${50 * u}px Display`, color: C.good}}>ACTUAL</div>
          <div style={{...big, color: C.good, opacity: 0.65 + 0.35 * Math.sin(frame / 9)}}>?</div>
        </div>
      </div>
    </Page>
  );
};

export const SCENES: Record<string, React.FC<SceneProps>> = {
  headline: Headline, result: Result, last_week_chart: LastWeek, running_total_chart: RunningTotal, captain_chart: CaptainChart,
  captain_record: CaptainRecord, player: Player, transfer: Transfer, model_team: ModelTeam,
  build_steps: BuildSteps, numbers: Numbers, signals: Signals, experiments: Experiments, scoreboard: Scoreboard,
};
