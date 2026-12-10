import sharp from 'sharp';

import { detectEngagementControls, type EngagementSeeds } from './engagement-controls.js';
import { detectTikTokLiveFeed } from './live-feed.js';

export type TikTokScreenKind = 'fyp' | 'following' | 'live' | 'comments' | 'search' | 'off_feed';

export interface TikTokScreenIdentity {
    kind: TikTokScreenKind;
    confidence: number;
    reasons: string[];
}

interface PixelImage {
    data: Buffer;
    width: number;
    height: number;
    channels: number;
}

function sampleRegion(
    image: PixelImage,
    left: number,
    top: number,
    right: number,
    bottom: number,
    predicate: (r: number, g: number, b: number) => boolean,
): { hits: number; total: number; meanLuma: number } {
    const x0 = Math.max(0, Math.floor(left));
    const y0 = Math.max(0, Math.floor(top));
    const x1 = Math.min(image.width, Math.ceil(right));
    const y1 = Math.min(image.height, Math.ceil(bottom));
    let hits = 0;
    let total = 0;
    let lumaSum = 0;
    for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
            const offset = (y * image.width + x) * image.channels;
            const r = image.data[offset]!;
            const g = image.data[offset + 1]!;
            const b = image.data[offset + 2]!;
            total += 1;
            lumaSum += 0.299 * r + 0.587 * g + 0.114 * b;
            if (predicate(r, g, b)) hits += 1;
        }
    }
    return { hits, total, meanLuma: total > 0 ? lumaSum / total : 0 };
}

function looksLikeCommentSheet(image: PixelImage): boolean {
    const top = sampleRegion(image, 0, 0, image.width, image.height * 0.32, () => false);
    const sheet = sampleRegion(
        image,
        0,
        image.height * 0.42,
        image.width,
        image.height * 0.92,
        () => false,
    );
    return sheet.meanLuma > 185 && top.meanLuma < 140 && (sheet.meanLuma - top.meanLuma) > 55;
}

function looksLikeSearchPage(image: PixelImage): boolean {
    const query = sampleRegion(
        image,
        image.width * 0.08,
        image.height * 0.07,
        image.width * 0.78,
        image.height * 0.15,
        () => false,
    );
    const bottom = sampleRegion(image, 0, image.height * 0.88, image.width, image.height, () => false);
    return query.meanLuma > 200 && bottom.meanLuma > 90;
}

/** Dark full-width TikTok tab bar with a few bright icon pixels. */
function looksLikeTikTokTabBar(image: PixelImage): boolean {
    const bar = sampleRegion(
        image,
        0,
        image.height * 0.90,
        image.width,
        image.height,
        () => false,
    );
    if (bar.meanLuma > 55) return false;
    const icons = sampleRegion(
        image,
        image.width * 0.05,
        image.height * 0.90,
        image.width * 0.95,
        image.height * 0.99,
        (r, g, b) => (0.299 * r + 0.587 * g + 0.114 * b) > 170,
    );
    return icons.total > 0 && (icons.hits / icons.total) > 0.015;
}

/**
 * SpringBoard / home: no near-black TikTok tab bar, and the mid-grid has
 * several saturated color blobs (app icons) rather than video content.
 */
function looksLikeSpringboard(image: PixelImage): boolean {
    const bar = sampleRegion(image, 0, image.height * 0.90, image.width, image.height, () => false);
    if (bar.meanLuma < 40) return false;
    const grid = sampleRegion(
        image,
        image.width * 0.08,
        image.height * 0.18,
        image.width * 0.92,
        image.height * 0.72,
        (r, g, b) => {
            const max = Math.max(r, g, b);
            const min = Math.min(r, g, b);
            return max > 140 && (max - min) > 45;
        },
    );
    return grid.total > 0 && (grid.hits / grid.total) > 0.04;
}

/**
 * Home header tabs. TikTok's header is NOT a fixed two-tab row: accounts can
 * show LIVE / Community / <friend> / Following / Shop / For You, which pushes
 * "For You" far right (~81% on a 6-tab header vs ~72% on a 2-tab one). Fixed
 * sample bands therefore land on the WRONG label — a band tuned for For You
 * reads Shop and reports a confident false "forYouTabSelected", and the feed
 * scrolls Shop while logging FYP.
 *
 * The selected tab is marked by a short bright UNDERLINE directly beneath its
 * label. That marker is positional, not width-dependent, so locate it and then
 * decide which label it sits under. Returns the underline centre in pixels so
 * callers can tap the real tab instead of a hardcoded fraction.
 */
export interface HomeFeedTabInfo {
    tab: 'following' | 'forYou' | 'other' | 'unknown';
    /** Centre x of the selected tab's underline, in pixels. */
    selectedX?: number;
    /** Centre y of the tab labels, in pixels. */
    labelY?: number;
}

export function detectHomeFeedTabInfo(image: PixelImage): HomeFeedTabInfo {
    const labelTop = image.height * 0.055;
    const labelBottom = image.height * 0.105;
    // The underline is a THIN bar (~4px on a 2796px-tall screen) immediately
    // under the selected label, measured at 10.6-10.8% of height. Keep the band
    // tight: widen it and persistent overlays (the "Rewards" badge at ~18-26%
    // width, screen-edge artefacts) dominate and the wrong tab is picked.
    const underlineTop = image.height * 0.104;
    const underlineBottom = image.height * 0.112;
    const isBright = (r: number, g: number, b: number) => (0.299 * r + 0.587 * g + 0.114 * b) > 205;

    // Find contiguous bright columns in the underline band.
    const columns: number[] = [];
    for (let x = 0; x < image.width; x += 2) {
        let hits = 0;
        for (let y = underlineTop; y < underlineBottom; y += 2) {
            const offset = (Math.floor(y) * image.width + x) * image.channels;
            if (isBright(image.data[offset]!, image.data[offset + 1]!, image.data[offset + 2]!)) hits += 1;
        }
        columns.push(hits);
    }
    let best: { start: number; end: number } | undefined;
    let start: number | undefined;
    for (let index = 0; index < columns.length; index++) {
        const solid = columns[index]! >= 2;
        if (solid && start === undefined) start = index;
        if ((!solid || index === columns.length - 1) && start !== undefined) {
            const width = (index - start) * 2;
            // An underline is a short bar — roughly 3-9% of screen width. Pick
            // the candidate CLOSEST to that, not the widest run: overlays are
            // wider and would always win a max-width contest.
            if (width > image.width * 0.03 && width < image.width * 0.09) {
                const ideal = image.width * 0.055;
                const bestWidth = best ? (best.end - best.start) * 2 : undefined;
                if (bestWidth === undefined
                    || Math.abs(width - ideal) < Math.abs(bestWidth - ideal)) {
                    best = { start, end: index };
                }
            }
            start = undefined;
        }
    }
    if (!best) return { tab: 'unknown' };

    const selectedX = ((best.start + best.end) / 2) * 2;
    const labelY = (labelTop + labelBottom) / 2;

    // Which label is above the underline? Compare against the bright (selected)
    // label's own span rather than fixed global bands.
    const ratio = selectedX / image.width;
    // "For You" is always the right-most tab; Following sits left of Shop.
    // Anything in between on a long header (Shop, Community, a friend's name)
    // must NOT be treated as a feed.
    if (ratio > 0.74) return { tab: 'forYou', selectedX, labelY };
    if (ratio > 0.52 && ratio <= 0.74) return { tab: 'other', selectedX, labelY };
    if (ratio > 0.30) return { tab: 'following', selectedX, labelY };
    return { tab: 'other', selectedX, labelY };
}

/**
 * Locate the right-most header label ("For You" is always last) so callers can
 * tap the real tab. Returns pixel centre, or undefined when the header is not
 * legible. Replaces hardcoded width fractions, which break whenever TikTok adds
 * a header tab (LIVE / Community / Shop / a friend's name).
 */
export function locateForYouTab(image: PixelImage): { x: number; y: number } | undefined {
    // Prefer the selected-tab underline: it is an exact, unambiguous marker of
    // where the active tab sits. Glyph scanning below is the fallback for when
    // For You is NOT selected (no underline under it to find).
    const info = detectHomeFeedTabInfo(image);
    if (info.tab === 'forYou' && info.selectedX !== undefined && info.labelY !== undefined) {
        return { x: Math.round(info.selectedX), y: Math.round(info.labelY) };
    }
    const y0 = image.height * 0.055;
    const y1 = image.height * 0.105;
    const isBright = (r: number, g: number, b: number) => (0.299 * r + 0.587 * g + 0.114 * b) > 150;
    // Ignore the search glyph in the far-right corner.
    const limit = image.width * 0.93;
    let lastEnd: number | undefined;
    let lastStart: number | undefined;
    let runStart: number | undefined;
    for (let x = 0; x < limit; x += 2) {
        let hits = 0;
        for (let y = y0; y < y1; y += 2) {
            const offset = (Math.floor(y) * image.width + x) * image.channels;
            if (isBright(image.data[offset]!, image.data[offset + 1]!, image.data[offset + 2]!)) hits += 1;
        }
        const solid = hits >= 1;
        if (solid && runStart === undefined) runStart = x;
        if (!solid && runStart !== undefined) {
            // Join glyphs separated by narrow gaps into one word.
            if (lastEnd !== undefined && runStart - lastEnd < image.width * 0.035) {
                lastEnd = x;
            } else {
                lastStart = runStart;
                lastEnd = x;
            }
            runStart = undefined;
        }
    }
    if (lastStart === undefined || lastEnd === undefined) return undefined;
    if (lastEnd - lastStart < image.width * 0.03) return undefined;
    return { x: Math.round((lastStart + lastEnd) / 2), y: Math.round((y0 + y1) / 2) };
}

/** Back-compat wrapper. */
export function detectHomeFeedTab(image: PixelImage): 'following' | 'forYou' | 'unknown' {
    const info = detectHomeFeedTabInfo(image);
    return info.tab === 'other' ? 'unknown' : info.tab;
}

/**
 * The bottom bar tells us which SECTION we are in (Home / Friends / Inbox /
 * Profile). Shop and Profile are not the feed; without this check a Shop screen
 * that happens to have a dark bar reads as a feed and gets swiped.
 */
export function looksLikeHomeSectionSelected(image: PixelImage): boolean {
    // Home is the left-most bottom-bar item; when selected its icon+label are
    // bright white while the others are grey.
    // Measured on a 2796px screen: the bar's icons/labels occupy ~92-94.5% of
    // height. Sampling to 98.5% pulls in the home-indicator row, where "home"
    // is empty and the comparison inverts.
    const y0 = image.height * 0.920;
    const y1 = image.height * 0.945;
    const isBright = (r: number, g: number, b: number) => (0.299 * r + 0.587 * g + 0.114 * b) > 200;
    const home = sampleRegion(image, 0, y0, image.width * 0.2, y1, isBright);
    const others = sampleRegion(image, image.width * 0.2, y0, image.width, y1, isBright);
    if (home.total < 10 || others.total < 10) return false;
    const homeRatio = home.hits / home.total;
    const otherRatio = others.hits / others.total;
    return homeRatio > 0.015 && homeRatio > otherRatio;
}

function feedKindFromImage(
    image: PixelImage,
    confidence: number,
    reasons: string[],
    preferredFeed: 'following' | 'forYou' = 'forYou',
): TikTokScreenIdentity {
    const info = detectHomeFeedTabInfo(image);
    // A selected tab that is neither feed (Shop, Community, a friend's tab) is
    // NOT the feed. Treat it as off_feed so the caller navigates back instead of
    // swiping a shopping surface and reporting a healthy warmup.
    if (info.tab === 'other') {
        return {
            kind: 'off_feed',
            confidence: 0.8,
            reasons: [...reasons, 'nonFeedTabSelected'],
        };
    }
    if (info.tab === 'following') {
        return { kind: 'following', confidence, reasons: [...reasons, 'followingTabSelected'] };
    }
    if (info.tab === 'forYou') {
        return { kind: 'fyp', confidence, reasons: [...reasons, 'forYouTabSelected'] };
    }
    // Tab marker not readable. If the bottom bar says we are not even in Home,
    // do not guess a feed.
    if (!looksLikeHomeSectionSelected(image)) {
        return {
            kind: 'off_feed',
            confidence: 0.7,
            reasons: [...reasons, 'feedTabUnknownNotHomeSection'],
        };
    }
    // In Home, marker unreadable (dark clip under the header). Fall back to the
    // caller's intended feed, but keep confidence low so callers re-check.
    if (preferredFeed === 'following') {
        return {
            kind: 'following',
            confidence: Math.min(confidence, 0.66),
            reasons: [...reasons, 'feedTabUnknownPreferredFollowing'],
        };
    }
    return { kind: 'fyp', confidence: Math.min(confidence, 0.6), reasons: [...reasons, 'feedTabUnknown'] };
}

/**
 * TikTok photo carousels show a row of page dots above the caption / tab bar.
 * Detect 2+ bright local peaks along that horizontal strip.
 */
export function detectTikTokCarouselFromImage(image: PixelImage): boolean {
    const y0 = Math.floor(image.height * 0.56);
    const y1 = Math.floor(image.height * 0.72);
    const x0 = Math.floor(image.width * 0.22);
    const x1 = Math.floor(image.width * 0.78);
    const columnMax: number[] = [];
    for (let x = x0; x < x1; x += 2) {
        let maxLuma = 0;
        for (let y = y0; y < y1; y += 2) {
            const offset = (y * image.width + x) * image.channels;
            const luma = 0.299 * image.data[offset]! + 0.587 * image.data[offset + 1]! + 0.114 * image.data[offset + 2]!;
            if (luma > maxLuma) maxLuma = luma;
        }
        columnMax.push(maxLuma);
    }
    let peaks = 0;
    for (let index = 3; index < columnMax.length - 3; index++) {
        const value = columnMax[index]!;
        if (value < 200) continue;
        if (value >= columnMax[index - 1]! && value >= columnMax[index + 1]!
            && value > columnMax[index - 3]! + 25 && value > columnMax[index + 3]! + 25) {
            peaks += 1;
            index += 6;
        }
    }
    return peaks >= 2;
}

export async function detectTikTokCarousel(screenshot: Buffer): Promise<boolean> {
    const { data, info } = await sharp(screenshot).raw().ensureAlpha().toBuffer({ resolveWithObject: true });
    return detectTikTokCarouselFromImage({
        data, width: info.width, height: info.height, channels: info.channels,
    });
}

/**
 * Classify TikTok surface. Engagement rail wins over Live heuristics so dark
 * FYP clips are not mistaken for Live and relaunched forever.
 * Home feed tabs distinguish Following vs For You when visible.
 */
export async function identifyTikTokScreen(
    screenshot: Buffer,
    scale: number,
    seeds?: EngagementSeeds,
    options?: { preferredFeed?: 'following' | 'forYou' },
): Promise<TikTokScreenIdentity> {
    const preferredFeed = options?.preferredFeed ?? 'forYou';
    const { data, info } = await sharp(screenshot).raw().ensureAlpha().toBuffer({ resolveWithObject: true });
    const image: PixelImage = { data, width: info.width, height: info.height, channels: info.channels };

    if (seeds) {
        const engagement = await detectEngagementControls(screenshot, scale, seeds);
        if (engagement && engagement.confidence >= 0.72) {
            return feedKindFromImage(image, engagement.confidence, [
                `engagementRail=${engagement.confidence.toFixed(3)}`,
            ], preferredFeed);
        }
    }

    const live = await detectTikTokLiveFeed(screenshot, scale);
    if (live.isLive) {
        return { kind: 'live', confidence: live.confidence, reasons: live.reasons };
    }

    if (looksLikeSearchPage(image)) {
        return { kind: 'search', confidence: 0.85, reasons: ['searchQueryField'] };
    }
    if (looksLikeCommentSheet(image)) {
        return { kind: 'comments', confidence: 0.8, reasons: ['lightCommentSheet'] };
    }
    if (looksLikeSpringboard(image)) {
        return { kind: 'off_feed', confidence: 0.9, reasons: ['springboard'] };
    }
    if (looksLikeTikTokTabBar(image)) {
        return feedKindFromImage(image, 0.62, ['tiktokTabBar'], preferredFeed);
    }

    // Never assume FYP — SpringBoard and random sheets used to get stuck here
    // while the loop kept liking/swiping on the iOS home screen.
    return { kind: 'off_feed', confidence: 0.55, reasons: ['unrecognized'] };
}
