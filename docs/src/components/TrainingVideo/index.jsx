import React from "react";
import useBaseUrl from "@docusaurus/useBaseUrl";

function assetUrl(slug, ext) {
  return useBaseUrl(`training/${slug}/${slug}.${ext}`);
}

function external(href, children) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {children}
    </a>
  );
}

/**
 * Embeds a narrated training video from docs/static/training with its caption
 * track and download links.
 */
export default function TrainingVideo({ slug, title, nav, duration }) {
  const facts = [];
  if (nav) {
    facts.push(
      <React.Fragment key="nav">
        <strong>Where to find it:</strong> {nav}.{" "}
      </React.Fragment>,
    );
  }
  if (duration) {
    facts.push(
      <React.Fragment key="duration">
        <strong>Length:</strong> {duration}.
      </React.Fragment>,
    );
  }

  return (
    <>
      <video
        controls
        playsInline
        preload="metadata"
        poster={assetUrl(slug, "jpg")}
        aria-label={title ? `Training video: ${title}` : `Training video: ${slug}`}
      >
        <source src={assetUrl(slug, "mp4")} type="video/mp4" />
        <track
          kind="captions"
          label="English"
          srcLang="en"
          src={assetUrl(slug, "vtt")}
          default
        />
        Your browser cannot play this video. Download it from{" "}
        {external(assetUrl(slug, "mp4"), "the media folder")}.
      </video>
      {title ? <p>{title}.</p> : null}
      {facts.length > 0 ? <p>{facts}</p> : null}
      <p>
        {external(useBaseUrl("training/index.html"), "Player and full catalog")} &middot;{" "}
        {external(assetUrl(slug, "vtt"), "Captions")} &middot;{" "}
        {external(assetUrl(slug, "mp4"), "Video")}
      </p>
    </>
  );
}
