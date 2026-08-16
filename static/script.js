const pclass = document.getElementById("pclass");

const fareSuggestion =
    document.getElementById("fareSuggestion");

function updateFareSuggestion() {

    const selectedClass = pclass.value;

    if (selectedClass == "1") {

        fareSuggestion.innerText =
            "Suggested Fare Range: 50 - 500";

    }

    else if (selectedClass == "2") {

        fareSuggestion.innerText =
            "Suggested Fare Range: 15 - 80";

    }

    else {

        fareSuggestion.innerText =
            "Suggested Fare Range: 5 - 40";

    }

}

pclass.addEventListener("change", updateFareSuggestion);

updateFareSuggestion();