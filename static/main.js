const messageInput = document.getElementById("message");
const sendBtn = document.getElementById("sendBtn");
const responseDiv = document.getElementById("response");
const feedbackDiv = document.getElementById("feedback");

const INTENTS = [
"Cancel Trip","Cancellation Policy","Carry On Luggage Faq","Change Flight",
"Check In Luggage Faq","Complaints","Damaged Bag","Discounts","Fare Check",
"Flight Status","Flights Info","Insurance","Medical Policy","Missing Bag",
"Meal Preference","Pet Travel","Prohibited Items Faq","Seat Availability",
"Sports Music Gear"
];

sendBtn.addEventListener("click", async ()=>{
    const message = messageInput.value.trim();
    if(!message) return;
    responseDiv.innerHTML="Predicting...";
    feedbackDiv.innerHTML="";
    try{
        const res = await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message})});
        const data = await res.json();
        if(data.error){responseDiv.innerHTML=`Error: ${data.error}`;return;}
        responseDiv.innerHTML=`Predicted Intent: <b>${data.predicted_intent}</b><br>Confidence: ${data.confidence.toFixed(2)}`;
        if(data.ask_confirmation){showFeedbackOptions(message,data.predicted_intent);}
        else{feedbackDiv.innerHTML="";}
    }catch(err){responseDiv.innerHTML=`Error: ${err}`;}
});

function showFeedbackOptions(message,predictedIntent){
    feedbackDiv.innerHTML=`
    <p>Was this prediction correct?</p>
    <button id="yesBtn">Yes</button>
    <button id="noBtn">No</button>
    <div id="correctIntentDiv"></div>
    `;
    document.getElementById("yesBtn").onclick=()=>submitFeedback(message,predictedIntent,true);
    document.getElementById("noBtn").onclick=()=>showCorrectIntentDropdown(message,predictedIntent);
}

function showCorrectIntentDropdown(message,predictedIntent){
    const div = document.getElementById("correctIntentDiv");
    let options = INTENTS.map(i=>`<option value="${i}">${i}</option>`).join("");
    div.innerHTML=`<select id="correctIntentSelect">${options}</select><button id="submitCorrectBtn">Submit</button>`;
    document.getElementById("submitCorrectBtn").onclick=()=>submitFeedback(message,predictedIntent,false,document.getElementById("correctIntentSelect").value);
}

async function submitFeedback(message,predictedIntent,correct,correctIntent=null){
    try{
        const payload={message,predicted_intent:predictedIntent,correct};
        if(correctIntent) payload.correct_intent=correctIntent;
        const res = await fetch("/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
        const data = await res.json();
        feedbackDiv.innerHTML=data.response||"Feedback saved!";
        messageInput.value="";
    }catch(err){feedbackDiv.innerHTML=`Error saving feedback: ${err}`;}
}
