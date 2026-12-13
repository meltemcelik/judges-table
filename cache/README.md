# cache

Raw JSON responses of the decision models, keyed by request hash.
Reruns read from here and make no API calls.

The stateless P4 judge cache stores validated entries under
`cache/judge_cache/<provider>/<model>/<direction>/round<N>/<hash[:2]>/<hash>.json`
(gitignored via `.gitignore`). See [`src/deciders/README.md`](../src/deciders/README.md).

Owner: Member 3
