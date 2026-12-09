/*
 * Copyright (c) 2020-2024 Key4hep-Project.
 *
 * This file is part of Key4hep.
 * See https://key4hep.github.io/key4hep-doc/ for further info.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef CLUE_BACKEND_H
#define CLUE_BACKEND_H

#include <cstdint>
#include <vector>
#include <string>

template <uint8_t nDim>
struct ClueBackend;

enum class ClueCoordinate { Cartesian, Polar };

using ResultMap = std::vector<std::vector<uint32_t>>;

// lifecycle
template <uint8_t nDim>
ClueBackend<nDim>* createBackend();

template <uint8_t nDim>
void destroyBackend(ClueBackend<nDim>* backend);

// setup
template <uint8_t nDim>
std::string setupBackend(ClueBackend<nDim>* backend, float dc, float rhoc, float dm, float seed_dc, int pointsPerBin,
                  ClueCoordinate coordinate = ClueCoordinate::Cartesian);

namespace clue {
class CLUECalorimeterHit;
}

template <uint8_t nDim>
ResultMap launchClustering(ClueBackend<nDim>* backend, const std::vector<clue::CLUECalorimeterHit>& hits,
                           ClueCoordinate coordinate);

ResultMap launchVertexing(ClueBackend<1>* backend, const std::vector<float>& zip, const std::vector<float>& pt);

#endif
