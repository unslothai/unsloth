# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GitHub GraphQL queries; include only referenced fragments, since GitHub rejects unused ones."""

F_ACTOR = """
fragment ActorFields on Actor {
  __typename
  login
  url
  avatarUrl
  ... on User { id databaseId name }
  ... on Bot { id databaseId }
  ... on Organization { id databaseId name }
}
"""

F_LABEL = """
fragment LabelFields on Label {
  id
  name
  color
  description
  createdAt
}
"""


def _q(parts: list[str], body: str) -> str:
    return "\n".join(parts + [body])


PRS_PAGE_QUERY_LIGHT = _q(
    [F_ACTOR, F_LABEL],
    """
query PRsPageLight($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: $first, after: $after, orderBy: {field: CREATED_AT, direction: ASC}) {
      pageInfo { hasNextPage endCursor }
      totalCount
      nodes {
        id databaseId number title body state isDraft
        createdAt updatedAt closedAt mergedAt
        url
        author { ...ActorFields }
        labels(first: 50) { nodes { ...LabelFields } }
        comments(first: 30) {
          totalCount
          pageInfo { hasNextPage endCursor }
          nodes {
            id databaseId createdAt updatedAt url body
            author { ...ActorFields }
          }
        }
      }
    }
  }
  rateLimit { cost remaining resetAt }
}
""",
)

ISSUES_PAGE_QUERY_LIGHT = _q(
    [F_ACTOR, F_LABEL],
    """
query IssuesPageLight($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    issues(first: $first, after: $after, orderBy: {field: CREATED_AT, direction: ASC}) {
      pageInfo { hasNextPage endCursor }
      totalCount
      nodes {
        id databaseId number title body state
        createdAt updatedAt closedAt
        url
        author { ...ActorFields }
        labels(first: 50) { nodes { ...LabelFields } }
        comments(first: 30) {
          totalCount
          pageInfo { hasNextPage endCursor }
          nodes {
            id databaseId createdAt updatedAt url body
            author { ...ActorFields }
          }
        }
      }
    }
  }
  rateLimit { cost remaining resetAt }
}
""",
)

COMMITS_PAGE_QUERY = """
query CommitsPage($owner: String!, $name: String!, $first: Int!, $after: String, $branch: String!) {
  repository(owner: $owner, name: $name) {
    ref(qualifiedName: $branch) {
      target {
        ... on Commit {
          history(first: $first, after: $after) {
            pageInfo { hasNextPage endCursor }
            totalCount
            nodes {
              oid
              message
              messageHeadline
              committedDate
              authoredDate
              url
              additions deletions changedFilesIfAvailable
              author { name email date user { login id } }
              committer { name email date user { login id } }
              parents(first: 3) { nodes { oid } }
              associatedPullRequests(first: 5) { nodes { number url state } }
            }
          }
        }
      }
    }
  }
  rateLimit { cost remaining resetAt }
}
"""

REPO_META_QUERY = """
query RepoMeta($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    id databaseId name nameWithOwner description url
    createdAt updatedAt pushedAt
    isArchived isDisabled isFork isPrivate
    primaryLanguage { name }
    languages(first: 20, orderBy: {field: SIZE, direction: DESC}) {
      edges { size node { name } }
      totalSize
    }
    stargazerCount forkCount watchers { totalCount }
    diskUsage
    licenseInfo { key name }
    homepageUrl
    defaultBranchRef { name }
  }
  rateLimit { cost remaining resetAt }
}
"""
