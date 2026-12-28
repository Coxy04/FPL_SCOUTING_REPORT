// Shared look and motion. Series colours were checked for colour-blind separation on this background.
import {loadFont} from '@remotion/fonts';
import React from 'react';
import {AbsoluteFill, Easing, interpolate, spring, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';

loadFont({family: 'Display', url: staticFile('fonts/InterDisplay-Black.otf'), weight: '900'});
loadFont({family: 'Display', url: staticFile('fonts/InterDisplay-Bold.otf'), weight: '700'});
loadFont({family: 'Body', url: staticFile('fonts/Inter-Medium.otf'), weight: '500'});

export const C = {
  bg: '#0f1512', panel: '#18211c', panel2: '#212c26', line: '#33423a', ink: '#f2f6f2', ink2: '#b7c3ba', muted: '#8a988f',
  model: '#199e70', pick: '#c98500', average: '#9085e9', good: '#45c27a', bad: '#e06555',
};
export const clamp = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'} as const;
export const fmt = (n: number, dp = 1) => n.toFixed(Number.isInteger(n) ? 0 : dp);
export const signed = (n: number) => (n > 0 ? '+' : n < 0 ? '−' : '') + fmt(Math.abs(n));

export const useLayout = () => {
  const {width, height, durationInFrames, fps} = useVideoConfig();
  const tall = height > width;
  return {width, height, tall, durationInFrames, fps, u: Math.min(width, height) / 1080};
};
/** 0 to 1 spring that starts `delay` frames in. */
export const usePop = (delay = 0, damping = 14) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  return spring({frame: frame - delay, fps, config: {damping, mass: 0.7, stiffness: 130}});
};
/** 0 to 1 across [from, to] as fractions of the beat, so reveals keep pace with the narration. */
export const useSpan = (total: number, from: number, to: number) =>
  interpolate(useCurrentFrame(), [total * from, total * to], [0, 1], {...clamp, easing: Easing.inOut(Easing.cubic)});

export const Count: React.FC<{to: number; from?: number; delay?: number; frames?: number; dp?: number; plus?: boolean}> = ({to, from = 0, delay = 0, frames = 28, dp, plus}) => {
  const t = interpolate(useCurrentFrame(), [delay, delay + frames], [0, 1], {...clamp, easing: Easing.out(Easing.cubic)});
  const places = dp ?? (Number.isInteger(to) ? 0 : 1);
  const v = from + (to - from) * t;
  return <span style={{fontVariantNumeric: 'tabular-nums'}}>{plus ? (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(places) : v.toFixed(places)}</span>;
};

export const Backdrop: React.FC = () => {
  const frame = useCurrentFrame();
  const {u} = useLayout();
  const drift = (frame * 0.35) % 120;
  return (
    <AbsoluteFill style={{background: C.bg, overflow: 'hidden'}}>
      <AbsoluteFill style={{background: `radial-gradient(circle at ${50 + 22 * Math.sin(frame / 170)}% ${38 + 14 * Math.cos(frame / 210)}%, #1d3a2d 0%, transparent 58%)`}} />
      <div style={{position: 'absolute', left: '-50%', right: '-50%', bottom: '-32%', height: '95%', transform: 'perspective(900px) rotateX(64deg)', opacity: 0.32,
        backgroundImage: `linear-gradient(${C.line} 2px, transparent 2px), linear-gradient(90deg, ${C.line} 2px, transparent 2px)`,
        backgroundSize: `${120 * u}px ${120 * u}px`, backgroundPosition: `0 ${drift * u}px`,
        maskImage: 'linear-gradient(transparent, black 60%)', WebkitMaskImage: 'linear-gradient(transparent, black 60%)'}} />
    </AbsoluteFill>
  );
};

/** Every scene gets a slow push-in, so nothing on screen is ever fully still. */
export const Camera: React.FC<{total: number; children: React.ReactNode}> = ({total, children}) => {
  const frame = useCurrentFrame();
  const enter = usePop(0, 20);
  const exit = interpolate(frame, [total - 7, total], [0, 1], {...clamp, easing: Easing.in(Easing.cubic)});
  const push = interpolate(frame, [0, total], [1, 1.045]);
  return (
    <AbsoluteFill style={{transform: `translateX(${(1 - enter) * 9 - exit * 9}%) scale(${push * (0.94 + 0.06 * enter)})`, opacity: Math.min(1, enter * 1.6) * (1 - exit)}}>
      {children}
    </AbsoluteFill>
  );
};

export const Kicker: React.FC<{children: React.ReactNode}> = ({children}) => {
  const {u} = useLayout();
  const p = usePop(2);
  return <div style={{font: `700 ${42 * u}px Display`, color: C.ink2, opacity: p, transform: `translateY(${(1 - p) * 20}px)`}}>{children}</div>;
};

/** Caption that follows the voice, a few words at a time with the spoken word lit up. */
export const Captions: React.FC<{words: [string, number, number][]}> = ({words}) => {
  const frame = useCurrentFrame();
  const {fps, u, tall} = useLayout();
  const now = frame / fps;
  const size = tall ? 4 : 8;
  const groups: [string, number, number][][] = [];
  let current: [string, number, number][] = [];
  words.forEach((w) => {
    current.push(w);
    if (current.length >= size || /[.!?]$/.test(w[0])) { groups.push(current); current = []; }
  });
  if (current.length) groups.push(current);
  const group = groups.find((g, i) => now < (groups[i + 1]?.[0][1] ?? Infinity)) ?? [];
  return (
    <div style={{position: 'absolute', left: 0, right: 0, bottom: tall ? '21%' : '4.5%', display: 'flex', justifyContent: 'center', padding: '0 6%'}}>
      <div style={{background: 'rgba(9,13,11,.82)', borderRadius: 14 * u, padding: `${10 * u}px ${24 * u}px`, font: `${tall ? 900 : 700} ${(tall ? 66 : 38) * u}px Display`, textAlign: 'center', lineHeight: 1.2}}>
        {group.map((w, i) => (
          <span key={i} style={{color: now >= w[1] && now < (group[i + 1]?.[1] ?? Infinity) ? '#ffd166' : C.ink}}>{w[0]}{i < group.length - 1 ? ' ' : ''}</span>
        ))}
      </div>
    </div>
  );
};
