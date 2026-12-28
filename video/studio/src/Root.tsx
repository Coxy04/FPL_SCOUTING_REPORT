import React from 'react';
import {AbsoluteFill, Audio, Composition, Sequence, Still, interpolate, staticFile, useCurrentFrame} from 'remotion';
import {Backdrop, C, Camera, Captions, fmt, useLayout} from './kit';
import {SCENES} from './scenes';

type Beat = {visual: string; player: string; on_screen: string; audio: string; frames: number; words: [string, number, number][]};
type Props = {facts: any; cards: Record<string, any>; beats: Beat[]; thumb?: {predicted: number; actual: number | string; name: string; text: string}};
export const FPS = 30;

const Frame: React.FC<{facts: any; total: number}> = ({facts, total}) => {
  const {u, tall} = useLayout();
  const frame = useCurrentFrame();
  return (
    <>
      <div style={{position: 'absolute', top: tall ? '7%' : '3.4%', left: tall ? '6%' : '3%', right: tall ? '6%' : '3%', display: 'flex', justifyContent: 'space-between', font: `900 ${32 * u}px Display`, color: C.ink}}>
        <span>Model <span style={{color: C.good}}>vs</span> Reality</span><span style={{color: C.ink2}}>GW{facts.gameweek}</span>
      </div>
      <div style={{position: 'absolute', bottom: 0, left: 0, height: 7 * u, width: `${interpolate(frame, [0, total], [0, 100])}%`, background: C.model}} />
    </>
  );
};

const Video: React.FC<Props> = ({facts, cards, beats}) => {
  const total = beats.reduce((n, b) => n + b.frames, 0);
  let at = 0;
  return (
    <AbsoluteFill style={{background: C.bg}}>
      <Backdrop />
      {beats.map((b, i) => {
        const from = at;
        at += b.frames;
        const Scene = SCENES[b.visual];
        // Results land with a thud at the same moment the number does (see Result).
        const hit = b.visual === 'result' ? Math.min(46, Math.round(b.frames * 0.3)) : b.visual === 'transfer' ? Math.round(b.frames * 0.3) : b.visual === 'captain_chart' && b.player ? Math.round(b.frames * 0.62) : null;
        return (
          <Sequence key={i} from={from} durationInFrames={b.frames}>
            <Camera total={b.frames}><Scene facts={facts} cards={cards} player={b.player} text={b.on_screen} total={b.frames} /></Camera>
            <Captions words={b.words} />
            <Audio src={staticFile(b.audio)} />
            {i ? <Audio src={staticFile('sfx/whoosh.wav')} volume={0.22} /> : null}
            {hit !== null ? <Sequence from={hit}><Audio src={staticFile('sfx/hit.wav')} volume={0.45} /></Sequence> : null}
          </Sequence>
        );
      })}
      <Frame facts={facts} total={total} />
    </AbsoluteFill>
  );
};

// Thumbnail: a number clash readable at phone size. No badges or photos, which the Premier League owns.
const Thumb: React.FC<Props & {words: boolean}> = ({thumb, words}) => {
  if (!thumb) return null;
  const waiting = typeof thumb.actual === 'string';    // no result yet, so neither good nor bad
  const up = thumb.actual >= thumb.predicted;
  const name = thumb.name.replace(/^[A-Z]\.\s?/, '');
  const said = fmt(thumb.predicted);
  return (
    <AbsoluteFill style={{background: C.bg, color: C.ink, fontFamily: 'Display', overflow: 'hidden'}}>
      <AbsoluteFill style={{background: waiting ? '#5b4fc7' : up ? '#12824f' : '#b3271b', clipPath: 'polygon(47% 0, 100% 0, 100% 100%, 35% 100%)'}} />
      <div style={{position: 'absolute', left: 40, top: 40, fontWeight: 900, fontSize: 60, color: C.ink2}}>MODEL</div>
      <div style={{position: 'absolute', right: 44, top: 40, fontWeight: 900, fontSize: 60}}>REALITY</div>
      <div style={{position: 'absolute', left: 36, top: words ? 130 : 160, fontWeight: 900, fontSize: said.length > 1 ? (words ? 230 : 260) : words ? 340 : 400, letterSpacing: '-0.05em', lineHeight: 1, color: C.ink2}}>{said}</div>
      <div style={{position: 'absolute', right: 50, top: words ? 90 : 110, fontWeight: 900, fontSize: words ? 400 : 500, letterSpacing: '-0.06em', lineHeight: 1}}>{thumb.actual}</div>
      {words ? <div style={{position: 'absolute', left: 0, right: 0, bottom: 0, background: '#ffd166', color: '#111', fontWeight: 900, fontSize: 118, lineHeight: 1, padding: '24px 40px 30px', letterSpacing: '-0.03em', textAlign: 'center', whiteSpace: 'nowrap'}}>{thumb.text.toUpperCase()}</div>
        : <div style={{position: 'absolute', left: 40, bottom: 44, fontWeight: 900, fontSize: Math.min(92, 680 / name.length), letterSpacing: '-0.03em'}}>{name}</div>}
    </AbsoluteFill>
  );
};

const empty: Props = {facts: {gameweek: 0}, cards: {}, beats: [], thumb: undefined};
const length = ({props}: {props: Props}) => ({durationInFrames: Math.max(1, props.beats.reduce((n, b) => n + b.frames, 0))});
export const Root: React.FC = () => (
  <>
    <Composition id="Main" component={Video} width={1920} height={1080} fps={FPS} durationInFrames={1} defaultProps={empty} calculateMetadata={length} />
    <Composition id="Short" component={Video} width={1080} height={1920} fps={FPS} durationInFrames={1} defaultProps={empty} calculateMetadata={length} />
    <Still id="ThumbNumbers" component={Thumb as React.FC<any>} width={1280} height={720} defaultProps={{...empty, words: false}} />
    <Still id="ThumbWords" component={Thumb as React.FC<any>} width={1280} height={720} defaultProps={{...empty, words: true}} />
  </>
);
