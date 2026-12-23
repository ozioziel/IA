import React from 'react';
import {Composition} from 'remotion';
import {TOTAL} from './puntos';
import {Video} from './Video';

export const Raiz = () => <Composition id="Senas" component={Video} width={1920} height={1080} fps={30} durationInFrames={TOTAL} />;
